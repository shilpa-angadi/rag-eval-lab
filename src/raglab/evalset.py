"""The labelled query set the eval harness scores against.

Each query is tied to one tenant and the doc ids a correct retriever should return. The wording is
deliberately *not* copied from the articles (a user says "my parcel is lost", the article says
"track your order"), so lexical-only retrieval has to work for its score rather than match strings.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class EvalQuery:
    """A query, the tenant it belongs to, and the set of doc ids that answer it."""

    query: str
    tenant: str
    relevant: frozenset[str] = field(default_factory=frozenset)


EVAL_QUERIES: tuple[EvalQuery, ...] = (
    # acme
    EvalQuery("how do I get a copy of an old bill", "acme", frozenset({"acme-billing-invoice"})),
    EvalQuery("change the credit card you charge", "acme", frozenset({"acme-billing-card"})),
    EvalQuery("can I get my money back for the year I did not use", "acme", frozenset({"acme-billing-refund"})),
    EvalQuery("my secret key leaked, make a new one", "acme", frozenset({"acme-api-keys"})),
    EvalQuery("I keep getting 429 too many requests", "acme", frozenset({"acme-api-ratelimit"})),
    EvalQuery("how do I check a webhook is really from you", "acme", frozenset({"acme-api-webhooks"})),
    EvalQuery("locked out, I forgot my login", "acme", frozenset({"acme-account-password"})),
    EvalQuery("set up a second factor on my login", "acme", frozenset({"acme-account-2fa"})),
    EvalQuery("add a colleague to our workspace", "acme", frozenset({"acme-account-seats"})),
    EvalQuery("give me a dump of everything on my account", "acme", frozenset({"acme-data-export"})),
    # globex
    EvalQuery("where is my parcel", "globex", frozenset({"globex-ship-track"})),
    EvalQuery("how many days until it arrives and is postage free", "globex", frozenset({"globex-ship-times"})),
    EvalQuery("do you post overseas and who pays customs", "globex", frozenset({"globex-ship-international"})),
    EvalQuery("I want to send something back", "globex", frozenset({"globex-returns-start"})),
    EvalQuery("the thing turned up smashed", "globex", frozenset({"globex-returns-faulty"})),
    EvalQuery("I cannot remember my password", "globex", frozenset({"globex-account-password"})),
    EvalQuery("ship to a different house", "globex", frozenset({"globex-account-address"})),
    EvalQuery("spend the voucher I was given", "globex", frozenset({"globex-account-giftcard"})),
    EvalQuery("which cards can I pay with", "globex", frozenset({"globex-pay-methods"})),
    EvalQuery("my card keeps getting rejected", "globex", frozenset({"globex-pay-declined"})),
)
