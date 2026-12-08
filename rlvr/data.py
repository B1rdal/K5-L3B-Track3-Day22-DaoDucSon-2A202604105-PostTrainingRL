"""Split tasks and calibrate offline group sampling."""

import json
import re
from collections import defaultdict, deque

from rlvr.prompting import prompt_hash


class _Parser:
    def __init__(self, text):
        self.text = text
        self.pos = 0

    def peek(self):
        while self.pos < len(self.text) and self.text[self.pos].isspace():
            self.pos += 1
        return self.text[self.pos:self.pos + 1]

    def atom(self):
        if self.peek() == "(":
            self.pos += 1
            value = self.expression(0)
            if self.peek() != ")":
                raise ValueError("missing closing parenthesis")
            self.pos += 1
            return value
        match = re.compile(r"-?[0-9]+").match(self.text, self.pos)
        if not match:
            raise ValueError("expected integer")
        self.pos = match.end()
        return str(int(match.group()))

    def expression(self, minimum):
        left = self.atom()
        precedence = {"+": 1, "-": 1, "*": 2}
        while (op := self.peek()) in precedence and precedence[op] >= minimum:
            self.pos += 1
            right = self.expression(precedence[op] + 1)
            if op != "-" and right < left:
                left, right = right, left
            left = f"({left}{op}{right})"
        return left

    def parse(self):
        value = self.expression(0)
        if self.peek():
            raise ValueError("unexpected trailing input")
        return value


def _name(value):
    return isinstance(value, str) and bool(value)


def _rate_index(rows):
    if not isinstance(rows, list):
        raise ValueError("expected calibration rows")
    index = {}
    for row in rows:
        if (not isinstance(row, dict) or not _name(row.get("id"))
                or not _name(row.get("family")) or row["id"] in index
                or type(row.get("c")) is not int or not 0 <= row["c"] <= 8
                or type(row.get("n", 8)) is not int or row.get("n", 8) != 8):
            raise ValueError("invalid or duplicate calibration row")
        index[row["id"]] = row
    return index



def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expected an expression string")
    return _Parser(expr).parse()


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    outputs = {key: [] for key in ("train_pool", "dev", "heldout")}
    priority = {"heldout": 0, "dev": 1, "train_pool": 2}
    candidates = []
    if not isinstance(rows, list):
        raise ValueError("expected a list of tasks")
    for row in rows:
        if not isinstance(row, dict) or not all(_name(row.get(k)) for k in ("id", "family", "expr")):
            raise ValueError("invalid task fields")
        split = row.get("split")
        if split not in tuple(outputs):
            raise ValueError("unknown split")
        if row["family"] in heldout_families:
            split = "heldout"
        elif split == "heldout":
            raise ValueError("unexpected held-out family")
        prompt = row.get("prompt")
        if not isinstance(prompt, list) or not all(isinstance(m, dict) and
                all(isinstance(m.get(k), str) for k in ("role", "content")) for m in prompt):
            raise ValueError("invalid prompt")
        try:
            canonical = json.dumps(row, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError) as error:
            raise ValueError("invalid task JSON") from error
        key = (row["id"], priority[split], canonical)
        candidates.append((key, split, row, prompt_hash(prompt), expr_fingerprint(row["expr"])))
    ids, prompts, expressions = set(), set(), set()
    for _, split, row, digest, expr in sorted(candidates, key=lambda item: item[0]):
        if row["id"] in ids or digest in prompts or expr in expressions:
            continue
        outputs[split].append(row)
        ids.add(row["id"])
        prompts.add(digest)
        expressions.add(expr)
    return outputs


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if type(p) not in (int, float) or not 0 <= p <= 1 or type(G) is not int or G < 1:
        raise ValueError("invalid probability or group size")
    return float(p ** G + (1 - p) ** G)


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if (any(type(x) is not int for x in (n, lo, hi)) or n < 0
            or not 0 <= lo <= hi <= 8 or type(per_family) is not bool):
        raise ValueError("invalid selection limits")
    rows = _rate_index(passrates).values()
    eligible = sorted((r for r in rows if lo <= r["c"] <= hi),
                      key=lambda r: (abs(r["c"] - 4), r["id"]))
    if len(eligible) < n:
        raise ValueError("insufficient eligible tasks")
    if not per_family:
        return [r["id"] for r in eligible[:n]]
    queues = defaultdict(deque)
    for row in eligible:
        queues[row["family"]].append(row["id"])
    families = deque(sorted(queues))
    selected = []
    while len(selected) < n:
        family = families.popleft()
        selected.append(queues[family].popleft())
        if queues[family]:
            families.append(family)
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    if type(G) is not int or G < 1 or not isinstance(ids, list):
        raise ValueError("invalid group size or IDs")
    index = _rate_index(passrates)
    if any(not _name(i) or i not in index for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("unknown or duplicate ID")
    return sum(zero_std_prob(index[i]["c"] / 8, G) for i in ids) / len(ids) if ids else 0.0
