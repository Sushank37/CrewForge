"""Scripted model fixture and independent brute-force oracle for the known stress case."""

from itertools import product

CARRIERS = tuple("ABCD")
CAPACITIES = {"Normal": (6, 5, 6, 6), "Disruption": (3, 6, 4, 6)}
REQUIREMENTS = [
    "Optimize the two scenarios independently with dispatches and invoice workings",
    "Certify all operationally admissible exact rosters",
    "Optimize a common roster and quantify both comparisons",
    "Prove reduced-limit infeasibility and both restoration thresholds",
    "Determine minimax decisions and ties at all 51 rebate settings",
    "Give a source-backed final decision memo",
]


class Expressions:
    def __init__(self):
        self.nodes = []

    def add(self, op, *args, value=None):
        self.nodes.append({"op": op, "args": list(args), "value": value})
        return len(self.nodes) - 1

    def n(self, value):
        return self.add("number", value=str(value))

    def v(self, value):
        return self.add("var", value=value)

    def sum(self, *values):
        total, *rest = values
        for value in rest:
            total = self.add("add", total, value)
        return total


def scenario(name, caps, defect):
    e = Expressions()
    x_names = [f"x_{c}" for c in CARRIERS]
    y_names = [f"y_{c}" for c in CARRIERS]
    x = [e.v(key) for key in x_names]
    y = [e.v(key) for key in y_names]
    zero, one, three, four, five = (e.n(i) for i in (0, 1, 3, 4, 5))
    used = {key: e.add("lt", zero, value) for key, value in zip(CARRIERS, x, strict=True)}
    used_count = e.sum(*(e.add("if", condition, one, zero) for condition in used.values()))
    constraints = [
        e.add("le", used_count, three),
        e.add("le", e.sum(*y[:2]), three),
    ]
    if defect != "terminal":
        constraints.append(e.add("le", e.sum(*x[:2]), e.n(8)))
    invoices = {}
    for i, key in enumerate(CARRIERS):
        fixed, marginal = [(120, 45), (90, 58), (160, 62), (70, 40)][i]
        if defect == "fee" and key == "C":
            fixed = 120
        if key in ("A", "D"):
            cheap = e.add("min", x[i], four)
            extra = e.add("max", zero, e.add("sub", x[i], four))
            charge = e.sum(e.n(fixed), e.add("mul", cheap, e.n(marginal)),
                           e.add("mul", extra, e.n(65)))
        else:
            charge = e.sum(e.n(fixed), e.add("mul", x[i], e.n(marginal)))
        invoices[f"invoice_{key}"] = e.add("if", used[key], charge, zero)
    joint = e.add("if", e.add(
        "or" if defect == "rebate" else "and", e.add("le", five, x[1]),
        e.add("le", three, x[2]),
    ), one, zero)
    rebate_a = e.add("if", e.add("le", four, x[0]), e.n(65), zero)
    rebate_d = e.add("if", e.add("le", five, x[3]), e.n(40), zero)
    gross = e.sum(*invoices.values())
    without_bc = e.add("sub", gross, e.sum(rebate_a, rebate_d))
    rebate_bc = e.add("mul", e.n(50), joint)
    net = e.add("sub", without_bc, rebate_bc)
    singles = e.sum(*(e.add("if", e.add("eq", value, one), one, zero) for value in x))
    return {
        "name": name, "program": {
            "domains": [
                {"name": key, "lower": 0, "upper": cap}
                for key, cap in zip(x_names + y_names, (*caps, 3, 3, 4, 0), strict=True)
            ],
            "nodes": e.nodes, "constraints": constraints, "objective": zero, "direction": "min",
        },
        "keys": [{"name": k, "node": v} for k, v in used.items()],
        "sums": [{"variables": x_names, "total": 12}, {"variables": y_names, "total": 5}],
        "bounds": [{"variable": y_key, "at_most": x_key}
                   for x_key, y_key in zip(x_names, y_names, strict=True)],
        "project_suffix": 4,
        "columns": [{"name": k, "node": v} for k, v in {
            **invoices, "rebate_A": rebate_a, "rebate_BC": rebate_bc, "rebate_D": rebate_d,
            "gross": gross, "net": net, "before_BC": without_bc, "qualifies_BC": joint,
            "single_lot_carriers": singles,
            "gross_headroom": e.add("sub", e.n(970), gross),
            "net_headroom": e.add("sub", e.n(925), net),
        }.items()],
    }


def metric(column, factor=None):
    return {"column": column, "subtract_parameter_times": factor}


def leg(name, cash=970, *, common=False, objective="net", variable=False):
    net = metric("before_BC", "qualifies_BC") if variable else metric("net")
    limits = [{"metric": net, "upper": 925}]
    if cash is not None:
        limits.append({"metric": metric("gross"), "upper": cash})
    if common:
        limits.append({"metric": metric("single_lot_carriers"), "upper": 0})
    report = [{"name": "net_at_parameter", "metric": net}] if variable else []
    return {"scenario": name, "objective": net if objective == "net" else metric(objective),
            "limits": limits, "report": report}


def query(name, *legs, common=False, all_keys=False, keys=None, sweep=None):
    return {"name": name, "legs": list(legs), "mode": "common" if common else "separate",
            "show": "all_keys" if all_keys else "optimal_keys",
            "required_keys": keys, "sweep": sweep or []}


def proposal(defect=None):
    normal, disruption = (leg(name) for name in CAPACITIES)
    nc = leg("Normal", common=True)
    dc = leg("Disruption", common=True)
    restoration = leg("Disruption", None, common=True, objective="gross")
    # In a restoration query, the normal objective is zero or below any
    # disruption invoice. Minimax then reports the exact disruption threshold.
    nr = leg("Normal", common=True, objective="single_lot_carriers")
    queries = [
        query("Independent_optima", normal, disruption),
        query("Exact_roster_certificate", normal, disruption, all_keys=True),
        query("Common_roster_original", nc, dc, common=True),
        query("Reduced_cash_955", nc, leg("Disruption", 955, common=True), common=True),
        query("Restoration_threshold", nr, restoration, common=True),
        query("Signed_roster_threshold", nr, restoration, common=True) | {
            "required_keys_from": {"query": "Independent_optima", "scenario": "Normal"},
        },
        query("Rebate_sweep", nc, leg("Disruption", variable=True, common=True),
              common=True, sweep=list(range(51))),
    ]
    if defect == "objective":
        queries[2]["legs"][1]["objective"] = metric("gross")
    if defect == "scenario":
        queries[2] = query("Common_roster_original", nc, common=True)
    if defect == "omission":
        queries.pop()
    return {"requirements": REQUIREMENTS, "programs": [], "unresolved": [],
            "portfolio": {
                "scenarios": [scenario(name, caps, defect) for name, caps in CAPACITIES.items()],
                "queries": queries,
            }}


def oracle_dispatches(scenario_name, rebate=50, *, common=False):
    """Brute force with direct Python predicates. Does not call production model or tools."""
    capacities = CAPACITIES[scenario_name]
    for x in product(*(range(cap + 1) for cap in capacities)):
        a, b, c, d = x
        keys = tuple(k for k, qty in zip(CARRIERS, x, strict=True) if qty > 0)
        if sum(x) != 12 or len(keys) > 3 or a + b > 8 or (common and 1 in x):
            continue
        valid_y = []
        for ya, yb, yc in product(range(min(a, 3) + 1), range(min(b, 3) + 1),
                                 range(min(c, 4) + 1)):
            if ya + yb + yc == 5 and ya + yb <= 3:
                valid_y.append((ya, yb, yc, 0))
        if not valid_y:
            continue
        invoices = (
            0 if not a else 120 + sum(45 if i < 4 else 65 for i in range(a)),
            0 if not b else 90 + b * 58,
            0 if not c else 160 + c * 62,
            0 if not d else 70 + sum(40 if i < 4 else 65 for i in range(d)),
        )
        rebates = (65 if a >= 4 else 0, rebate if b >= 5 and c >= 3 else 0, 40 if d >= 5 else 0)
        gross = sum(invoices)
        yield keys, x, tuple(valid_y), invoices, rebates, gross, gross - sum(rebates)


def oracle_minima(rows, *, cash=970, target=-1):
    result = {}
    for row in rows:
        if row[-1] > 925 or (cash is not None and row[-2] > cash):
            continue
        key = row[0]
        value = row[target]
        if key not in result or value < result[key]:
            result[key] = value
    return result


def oracle_common(rebate=50):
    normal = oracle_minima(oracle_dispatches("Normal", common=True))
    disruption = oracle_minima(oracle_dispatches("Disruption", rebate, common=True))
    scores = {key: max(normal[key], disruption[key]) for key in normal.keys() & disruption.keys()}
    score = min(scores.values(), default=None)
    return score, tuple(sorted(key for key, value in scores.items() if value == score))


MEMO = """## Decision memo

Sign **B+C+D** under the original terms. Dispatch x=(0,5,3,4), y=(0,2,3,0) in
both scenarios (A,B,C,D order). Invoices are $0+$380+$346+$230=$956. The $50
joint rebate leaves $906 net, with $14 gross and $19 net headroom. This is
minimax-optimal, not simply feasible. It costs $906−$836=$70 extra on a normal
day and lowers worst-case net cost by $918−$906=$12 versus signing A+C+D.

### Independent plans and exact-roster proof

Normal-day A+C+D: x=(4,0,3,5), y=(2,0,3,0). Invoices $300+$0+$346+$295=$941;
A and D rebates $65+$40=$105; net $836. Headroom $29 gross and $89 net.
The disruption-day independent optimum is the B+C+D dispatch above.

| Exact roster | Normal minimum net | Disruption minimum net |
|---|---:|---:|
| A+B+C | Infeasible financially | Infeasible financially |
| A+C | $897 | Infeasible operationally |
| A+C+D | $836 | $918 |
| B+C+D | $906 | $906 |

C is essential because A+B can carry only three critical lots and D carries
none. C alone cannot carry 12 total; C+D cannot carry five critical lots;
B+C has aggregate capacity 11 normal and 10 in disruption; A+C has capacity
only seven in disruption. Four carriers exceed the roster limit. The
certificate enumerates every operational total allocation with one
feasible critical allocation per total vector. Critical lots do not alter
the invoice. Both candidate common rosters meet the two-lot minimum where
feasible. Their worst-case costs are max($836,$918)=$918 for A+C+D and
max($906,$906)=$906 for B+C+D.

### Cash and rebate risk

At $955 disruption gross no common roster works. Keeping the disruption
net cap at $925, the first feasible disruption invoice is $956 for B+C+D,
so restore $1. The original B+C+D dispatch works on both days. If A+C+D
is already signed, restore $3 to $958. Use its independent normal dispatch
and disruption x=(3,0,4,5), y=(1,0,4,0): invoices $255+$0+$408+$295=$958,
the $40 D rebate gives $918 net, and gross/net headroom is $0/$7 at the
restored limit. The two minimum disruption invoices prove any smaller
increase for the respective decision is insufficient.

With the original $970 gross ceiling, the best disruption B+C+D option
without the joint rebate uses x=(0,5,2,5), y=(0,3,2,0). Gross is
$380+$284+$295=$959 and net is $959−$40=$919. The best qualifying option
uses x=(0,5,3,4) with gross $956 and net $956−R; it satisfies the net cap
only for R≥31. The two B+C+D dispatches tie at R=37, where A+C+D still
wins globally. A+C+D's worst case stays $918; the B+C+D normal-day floor
is $906. Thus A+C+D wins for R=0–37, the rosters tie at R=38, and B+C+D
wins for R=39–50.

Sources: Document 1 for dispatch feasibility; Document 2 for the fixed
and marginal invoices; Document 3 for rebates, settlement timing and
both ceilings; Document 4 for common-roster minimax. Days are alternatives.
No scenario probabilities or constraints beyond the supplied terms are used."""
