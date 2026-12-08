"""Pass-at-k and paired, family-stratified intervals."""

from collections import defaultdict
from math import ceil, comb
from random import Random
from statistics import fmean

from rlvr.objectives import _finite


def _summary(tasks, ks):
    scores = {k: [] for k in ks}
    greedy = []
    all_rows = []
    for samples in tasks:
        all_rows.extend(samples)
        regular = [s["correct"] for s in samples if not s["greedy"]]
        greedy.extend(s["correct"] for s in samples if s["greedy"])
        for k in ks:
            scores[k].append(pass_at_k(len(regular), sum(regular), k))
    result = {f"pass_at_{k}": fmean(values) for k, values in scores.items()}
    result.update(greedy_accuracy=fmean(greedy), format_rate=fmean(r["formatted"] for r in all_rows),
                  truncation_rate=fmean(r["truncated"] for r in all_rows),
                  mean_length=fmean(r["length"] for r in all_rows))
    return result


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if any(type(x) is not int for x in (n, c, k)) or not 1 <= k <= n or not 0 <= c <= n:
        raise ValueError("invalid sample or success counts")
    return 1.0 - comb(n - c, k) / comb(n, k)


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if (not all(isinstance(mapping, dict) for mapping in (a, b, families))
            or not a or a.keys() != b.keys() or a.keys() != families.keys()
            or type(iters) is not int or iters < 1 or type(seed) is not int):
        raise ValueError("invalid bootstrap inputs")
    groups = defaultdict(list)
    for key in a:
        if (not isinstance(key, str) or not key or not isinstance(families[key], str)
                or not families[key] or not _finite(a[key]) or not _finite(b[key])):
            raise ValueError("invalid bootstrap observation")
    for key in sorted(a):
        groups[families[key]].append(a[key] - b[key])
    strata = [groups[family] for family in sorted(groups)]
    estimate = fmean(x for values in strata for x in values)
    rng = Random(seed)
    samples = sorted(fmean(values[rng.randrange(len(values))] for values in strata for _ in values)
                     for _ in range(iters))
    return estimate, samples[ceil(0.025 * iters) - 1], samples[ceil(0.975 * iters) - 1]


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if (not isinstance(rows, list) or not isinstance(k_list, (list, tuple, range))
            or any(type(k) is not int or k <= 0 for k in k_list) or len(set(k_list)) != len(k_list)):
        raise ValueError("invalid rows or k values")
    checkpoints = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if (not isinstance(row, dict) or any(not isinstance(row.get(k), str) or not row[k]
                for k in ("checkpoint", "family", "id"))
                or any(type(row.get(k)) is not bool for k in ("greedy", "formatted", "truncated"))
                or any(type(row.get(k)) is not int or row[k] < 0 for k in ("length", "sample_idx"))
                or type(row.get("correct")) is not int or row["correct"] not in (0, 1)):
            raise ValueError("invalid scored observation")
        checkpoints[row["checkpoint"]][row["id"]].append(row)
    result = {}
    for checkpoint, tasks in sorted(checkpoints.items()):
        families = defaultdict(list)
        for samples in tasks.values():
            family = samples[0]["family"]
            if (any(s["family"] != family for s in samples)
                    or len({s["sample_idx"] for s in samples}) != len(samples)
                    or sum(s["greedy"] for s in samples) != 1 or len(samples) < 2):
                raise ValueError("inconsistent task samples")
            families[family].append(samples)
        result[checkpoint] = _summary(tasks.values(), k_list)
        result[checkpoint]["by_family"] = {f: _summary(groups, k_list) for f, groups in sorted(families.items())}
    return result
