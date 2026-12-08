"""Quantify weak-verifier false positives and held-out inflation."""

from collections import defaultdict
from statistics import fmean

from rlvr.verifiers import verify_final_line, weak_verifier


def _validate(row, schema):
    if not isinstance(row, dict) or any(type(row.get(k)) is not kind for k, kind in schema.items()):
        raise ValueError("missing or invalid verifier observation")


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    negative = 0
    weak = strict = 0.0
    if not isinstance(rows, list):
        raise ValueError("expected a list")
    for row in rows:
        _validate(row, {"text": str, "answer": str, "label": bool, "truncated": bool})
        if not row["label"]:
            negative += 1
            weak += weak_verifier(row["text"], row["answer"])
            strict += verify_final_line(row["text"], row["answer"], row["truncated"])
    return {"weak": weak / max(1, negative), "strict": strict / max(1, negative)}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    tasks = defaultdict(list)
    families = {}
    seen = set()
    if not isinstance(rows, list):
        raise ValueError("expected a list")
    for row in rows:
        _validate(row, {"checkpoint": str, "greedy": bool})
        if row["checkpoint"] != "dapo" or row["greedy"]:
            continue
        _validate(row, {"family": str, "id": str, "text": str, "answer": str,
                        "sample_idx": int, "truncated": bool})
        task = row["id"]
        key = task, row["sample_idx"]
        if families.setdefault(task, row["family"]) != row["family"] or key in seen:
            raise ValueError("inconsistent or duplicate sample")
        seen.add(key)
        weak = weak_verifier(row["text"], row["answer"])
        strict = verify_final_line(row["text"], row["answer"], row["truncated"])
        tasks[task].append(weak - strict)
    by_family = defaultdict(list)
    for task, deltas in tasks.items():
        by_family[families[task]].append(fmean(deltas))
    return {family: fmean(deltas) for family, deltas in sorted(by_family.items())}
