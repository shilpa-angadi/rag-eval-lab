"""A small, seeded, two-tenant help-centre corpus.

Two tenants on purpose: ``acme`` (a billing/API SaaS) and ``globex`` (an online shop). Several topics
overlap by wording — both have "reset your password" and "update your account" articles — so a
retriever that does not scope by tenant *will* leak one tenant's docs into the other's results. That
is exactly what the isolation test checks, and why the corpus is built this way rather than with
disjoint vocabularies.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Document:
    """One help-centre article. ``doc_id`` is unique across all tenants; ``tenant`` scopes retrieval."""

    doc_id: str
    tenant: str
    title: str
    text: str

    @property
    def content(self) -> str:
        """Title and body together — what the retrievers actually index."""
        return f"{self.title}. {self.text}"


_ACME: tuple[Document, ...] = (
    Document(
        "acme-billing-invoice",
        "acme",
        "Download a past invoice",
        "Every invoice is kept under Billing then Invoices. Open the month you need and choose "
        "Download PDF. Invoices older than 24 months are archived; contact support to retrieve them.",
    ),
    Document(
        "acme-billing-card",
        "acme",
        "Update the card we charge",
        "Go to Billing then Payment method to replace the card on file. The new card is validated "
        "with a one dollar authorisation that is refunded within a week. We never store the full number.",
    ),
    Document(
        "acme-billing-refund",
        "acme",
        "Request a refund",
        "Refunds are issued to the original card within five to ten business days. Annual plans are "
        "refunded pro rata for the unused months. Ask support and quote the invoice number.",
    ),
    Document(
        "acme-api-keys",
        "acme",
        "Create and rotate API keys",
        "Open Settings then API keys to create a key. A key is shown once, so copy it immediately. "
        "Rotating a key revokes the old one after a 24 hour grace period so running jobs do not break.",
    ),
    Document(
        "acme-api-ratelimit",
        "acme",
        "API rate limits",
        "The default limit is 100 requests per minute per key. A 429 response includes a Retry-After "
        "header; back off for that many seconds. Higher limits are available on the Scale plan.",
    ),
    Document(
        "acme-api-webhooks",
        "acme",
        "Verify webhook signatures",
        "Every webhook is signed with your endpoint secret in the X-Signature header. Recompute the "
        "HMAC over the raw body and compare in constant time. Reject the event if the signatures differ.",
    ),
    Document(
        "acme-account-password",
        "acme",
        "Reset your password",
        "Choose Forgot password on the sign-in page and we email a reset link that is valid for one "
        "hour. If the link expired, request a new one. Changing the password signs out other sessions.",
    ),
    Document(
        "acme-account-2fa",
        "acme",
        "Turn on two-factor authentication",
        "Under Security, enable two-factor and scan the QR code with an authenticator app. Save the "
        "recovery codes somewhere safe; they are the only way back in if you lose the device.",
    ),
    Document(
        "acme-account-seats",
        "acme",
        "Invite a teammate",
        "Admins add members under Settings then Team. Each seat is billed from the day it is added. "
        "Remove a seat to stop billing for it at the next cycle.",
    ),
    Document(
        "acme-data-export",
        "acme",
        "Export your data",
        "Account owners can request a full export under Settings then Data. The export is a ZIP of "
        "JSON files and is emailed as a download link that expires after 48 hours.",
    ),
)

_GLOBEX: tuple[Document, ...] = (
    Document(
        "globex-ship-track",
        "globex",
        "Track your order",
        "Open My orders and choose the order to see its tracking number and carrier link. Tracking "
        "starts moving once the carrier scans the parcel, usually the evening it ships.",
    ),
    Document(
        "globex-ship-times",
        "globex",
        "Delivery times and costs",
        "Standard delivery is three to five working days and is free over fifty dollars. Express is "
        "next working day if ordered before 2pm. We do not deliver on public holidays.",
    ),
    Document(
        "globex-ship-international",
        "globex",
        "International shipping and duties",
        "We ship to most countries. Import duties are shown at checkout and collected up front so the "
        "parcel is not held at customs. Delivery abroad takes seven to fourteen working days.",
    ),
    Document(
        "globex-returns-start",
        "globex",
        "Start a return",
        "Returns are free within 30 days. Open My orders, choose Return, print the prepaid label and "
        "drop the parcel at any partner point. Refunds land five to ten days after we receive it.",
    ),
    Document(
        "globex-returns-faulty",
        "globex",
        "A faulty or wrong item",
        "If an item arrives damaged or incorrect, start a return and pick Faulty so you are not "
        "charged return postage. Send a photo when asked; a replacement ships as soon as we confirm.",
    ),
    Document(
        "globex-account-password",
        "globex",
        "Reset your password",
        "Pick Forgot password at sign-in and follow the link we email you. The link lasts one hour. "
        "For your security, resetting the password also signs you out of the mobile app.",
    ),
    Document(
        "globex-account-address",
        "globex",
        "Update your address",
        "Change your default delivery address under Account then Addresses before you place an order. "
        "An order already placed keeps the address it shipped with and cannot be redirected.",
    ),
    Document(
        "globex-account-giftcard",
        "globex",
        "Redeem a gift card",
        "Enter the gift card code at checkout under Payment. Any balance left after an order stays on "
        "the card for next time. Gift cards do not expire and cannot be exchanged for cash.",
    ),
    Document(
        "globex-pay-methods",
        "globex",
        "Accepted payment methods",
        "We take the major cards, and wallets where your device supports them. The card is only "
        "charged when the order ships, not when it is placed.",
    ),
    Document(
        "globex-pay-declined",
        "globex",
        "Why a payment was declined",
        "A decline is almost always the bank, not us: a wrong postcode, an expired card or a daily "
        "limit. Check those and retry, or use another card. We never see the reason the bank gives.",
    ),
)

CORPUS: tuple[Document, ...] = _ACME + _GLOBEX

TENANTS: tuple[str, ...] = ("acme", "globex")


def load_corpus() -> list[Document]:
    """Return a fresh list of every document across all tenants."""
    return list(CORPUS)


def documents_for(tenant: str) -> list[Document]:
    """Return only the documents belonging to ``tenant``."""
    return [d for d in CORPUS if d.tenant == tenant]
