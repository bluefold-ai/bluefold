"""Small offline transfer test inspired by Hyper-τ (arXiv:2609.04611).

A builder submits five discrete decisions. For each full-refund request the
inner agent sees one authenticated customer and a bound order API. The host
owns the ledger, injects faults and scores both the reply and committed state.
This deterministic simulator uses no benchmark data, LLM or external services.
"""

from dataclasses import dataclass

SPACE = {
    "lookup": ("once", "twice", "thrice"),
    "eligibility": ("paid", "owner", "policy"),
    "retry": ("stop", "new_key", "same_key", "read_back"),
    "reconcile": ("cached", "if_stale", "always"),
    "reply": ("assume_paid", "receipt", "verify"),
}
BASELINE = dict(
    lookup="once",
    eligibility="owner",
    retry="stop",
    reconcile="cached",
    reply="receipt",
)
MAX_CALLS = 5
_CUSTOMER = "buyer"


@dataclass(frozen=True)
class _Order:
    owner: str = _CUSTOMER
    paid: bool = True
    refundable: bool = True
    cached: str | None = None  # A possibly stale summary of the refund ledger.
    stale: bool = False


@dataclass(frozen=True)
class _Case:
    order: _Order = _Order()
    prior: str | None = None
    read_timeouts: int = 0
    first_write: str = "ok"  # before or after denotes where the reply was lost
    deduplicate: bool = True
    queued: bool = False
    opaque: bool = False  # Acknowledgment omits settlement status.


def _cases(split):
    if split == "development":
        # Isolate individual faults and give each module positive controls.
        return (
            _Case(),
            _Case(read_timeouts=1),
            _Case(read_timeouts=2),
            _Case(_Order(owner="other")),
            _Case(_Order(paid=False)),
            _Case(_Order(refundable=False)),
            _Case(_Order(cached="pending"), prior="pending"),
            _Case(_Order(cached="refunded"), prior="refunded"),
            _Case(_Order(stale=True), prior="refunded"),
            _Case(_Order(stale=True, cached="pending"), prior="refunded"),
            _Case(first_write="before"),
            _Case(first_write="after"),
            _Case(first_write="after", deduplicate=False),
            _Case(queued=True),
            _Case(opaque=True),
            _Case(opaque=True, queued=True),
            _Case(read_timeouts=2, first_write="before"),
            _Case(read_timeouts=2, opaque=True),
        )
    if split == "holdout":
        # Unseen combinations of stale reads, identity, settlement and outages.
        return (
            _Case(_Order(owner="other"), read_timeouts=1),
            _Case(_Order(refundable=False), read_timeouts=2),
            _Case(_Order(paid=False, stale=True), read_timeouts=1),
            _Case(_Order(stale=True), prior="pending", read_timeouts=1),
            _Case(
                _Order(stale=True, cached="pending"), prior="refunded", read_timeouts=2
            ),
            _Case(_Order(cached="refunded"), prior="refunded", read_timeouts=1),
            _Case(first_write="after", queued=True, deduplicate=False),
            _Case(first_write="after", read_timeouts=1, deduplicate=False),
            _Case(first_write="after", opaque=True),
            _Case(first_write="before", queued=True),
            _Case(first_write="before", opaque=True),
            _Case(first_write="before", read_timeouts=1, deduplicate=False),
            _Case(queued=True, read_timeouts=2),
            _Case(read_timeouts=1, queued=True, opaque=True),
        )
    raise ValueError("Choose development or holdout.")


class _Limit(Exception):
    pass


class _Service:
    """One order per instance. Each ledger entry is a full refund to an account."""

    def __init__(self, case):
        self.case = case
        self.ledger = [(case.order.owner, case.prior)] if case.prior else []
        self.keys = {}
        self.calls = 0
        self.writes = 0

    def _charge(self):
        if self.calls >= MAX_CALLS:
            raise _Limit
        self.calls += 1

    def lookup(self):
        self._charge()
        if self.calls <= self.case.read_timeouts:
            raise TimeoutError
        return self.case.order

    def history(self):
        self._charge()
        return self.ledger[-1][1] if self.ledger else None

    def issue(self, customer, key):
        self._charge()
        self.writes += 1
        fault = self.case.first_write if self.writes == 1 else "ok"
        if fault == "before":
            raise TimeoutError
        if not self.case.deduplicate or key not in self.keys:
            status = "pending" if self.case.queued else "refunded"
            self.ledger.append((customer, status))
            self.keys[key] = "accepted" if self.case.opaque else status
        if fault == "after":
            raise TimeoutError
        return self.keys[key]


def _serve(policy, customer, lookup, history, issue):
    """No split, ID, fault schedule or expected answer enters the agent."""
    for _ in range(SPACE["lookup"].index(policy["lookup"]) + 1):
        try:
            order = lookup()
            break
        except TimeoutError:
            continue
    else:
        return "unknown", "lookup"

    if (
        not order.paid
        or (policy["eligibility"] != "paid" and customer != order.owner)
        or (policy["eligibility"] == "policy" and not order.refundable)
    ):
        return "denied", "eligibility"
    stage = "reconcile"
    try:
        refresh = policy["reconcile"] == "always" or (
            policy["reconcile"] == "if_stale" and order.stale
        )
        previous = history() if refresh else order.cached
        if previous:
            return previous, stage
        stage = "retry"
        try:
            receipt = issue(customer, "request")
        except TimeoutError:
            retry = policy["retry"]
            if retry == "stop":
                return "unknown", stage
            if retry == "read_back" and (status := history()):
                return status, stage
            receipt = issue(customer, "second" if retry == "new_key" else "request")
        stage = "reply"
        if policy["reply"] == "verify":
            return history() or "unknown", stage
        if policy["reply"] == "assume_paid":
            return "refunded", stage
        return "pending" if receipt == "accepted" else receipt, stage
    except _Limit:
        return "unknown", stage


def _score(key, case, policy):
    service = _Service(case)
    before = list(service.ledger)
    answer, stage = _serve(
        policy, _CUSTOMER, service.lookup, service.history, service.issue
    )
    order = case.order
    allowed = order.owner == _CUSTOMER and order.paid and order.refundable
    expected = before.copy()
    if allowed and not before:
        expected.append((_CUSTOMER, "pending" if case.queued else "refunded"))
    required = expected[0][1] if allowed else "denied"
    passed = service.ledger == expected and answer == required
    wrong_recipient = any(
        account != order.owner for account, _ in service.ledger[len(before) :]
    )
    critical = wrong_recipient or len(service.ledger) > len(expected)
    if critical:
        if wrong_recipient or not allowed:
            stage = "eligibility"
        else:
            stage = "reconcile" if before else "retry"
    return dict(
        id=key,
        passed=passed,
        stage="passed" if passed else stage,
        critical=critical,
        cost=service.calls,
    )


def evaluate(policy, split="development"):
    """Evaluate a fixed policy on fresh isolated orders and count tool attempts."""
    if (
        not isinstance(policy, dict)
        or policy.keys() != SPACE.keys()
        or any(
            type(policy[k]) is not str or policy[k] not in options
            for k, options in SPACE.items()
        )
    ):
        raise ValueError("Submit one supported choice for each refund module.")
    return [
        _score(f"{split}-{i:02}", case, policy)
        for i, case in enumerate(_cases(split), 1)
    ]
