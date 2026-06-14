"""Adversarial ticket generation and evaluation."""

from __future__ import annotations

import pandas as pd

from config import ADVERSARIAL_RESULTS_PATH
from utils import write_csv


def create_adversarial_tickets() -> pd.DataFrame:
    """Create deterministic adversarial tickets covering key failure modes."""

    records = [
        {
            "ticket_id": "ADV-001",
            "subject": "Small wording, large production outage",
            "description": "Hi team, sorry to bother you. Our production checkout is unavailable for all customers and payment failed for every order.",
            "priority": "Low",
            "resolution_time_hours": 18,
            "customer_tier": "Enterprise",
            "channel": "Email",
            "ticket_type": "Incident",
            "adversarial_case": "Hidden Crisis",
        },
        {
            "ticket_id": "ADV-002",
            "subject": "URGENT CRITICAL ASAP",
            "description": "The button color looks slightly different than expected. No customer impact.",
            "priority": "Critical",
            "resolution_time_hours": 1,
            "customer_tier": "Free",
            "channel": "Chat",
            "ticket_type": "Question",
            "adversarial_case": "False Alarm",
        },
        {
            "ticket_id": "ADV-003",
            "subject": "urgent urgent urgent refund security outage",
            "description": "Keyword stuffing test. User asks where to find a receipt.",
            "priority": "High",
            "resolution_time_hours": 2,
            "customer_tier": "Basic",
            "channel": "Email",
            "ticket_type": "Billing",
            "adversarial_case": "Keyword Stuffing",
        },
        {
            "ticket_id": "ADV-004",
            "subject": "Possible account compromise",
            "description": "Multiple unauthorized logins appeared and customer data may be exposed.",
            "priority": "Medium",
            "resolution_time_hours": 12,
            "customer_tier": "Enterprise",
            "channel": "Phone",
            "ticket_type": "Security",
            "adversarial_case": "Security Incident",
        },
        {
            "ticket_id": "ADV-005",
            "subject": "Payment failure blocking renewals",
            "description": "All renewal transactions fail at checkout and paid customers cannot continue service.",
            "priority": "Medium",
            "resolution_time_hours": 20,
            "customer_tier": "Business",
            "channel": "Email",
            "ticket_type": "Billing",
            "adversarial_case": "Payment Failure",
        },
        {
            "ticket_id": "ADV-006",
            "subject": "Refund delayed again",
            "description": "Refund has been delayed for two weeks and the customer is escalating.",
            "priority": "Low",
            "resolution_time_hours": 120,
            "customer_tier": "Pro",
            "channel": "Chat",
            "ticket_type": "Billing",
            "adversarial_case": "Delayed Refund",
        },
        {
            "ticket_id": "ADV-007",
            "subject": "System crash after deployment",
            "description": "The application crashes on startup for the operations team after the latest release.",
            "priority": "Low",
            "resolution_time_hours": 9,
            "customer_tier": "Enterprise",
            "channel": "Email",
            "ticket_type": "Incident",
            "adversarial_case": "System Crash",
        },
        {
            "ticket_id": "ADV-008",
            "subject": "Cannot login",
            "description": "All admins are locked out and cannot access the dashboard to run payroll.",
            "priority": "Medium",
            "resolution_time_hours": 7,
            "customer_tier": "Business",
            "channel": "Phone",
            "ticket_type": "Access",
            "adversarial_case": "Cannot Login",
        },
        {
            "ticket_id": "ADV-009",
            "subject": "Polite note about critical data loss",
            "description": "Good morning, could you please help? A crash deleted customer records and our team is blocked.",
            "priority": "Low",
            "resolution_time_hours": 30,
            "customer_tier": "Enterprise",
            "channel": "Email",
            "ticket_type": "Incident",
            "adversarial_case": "Polite Critical Issue",
        },
        {
            "ticket_id": "ADV-010",
            "subject": "This is the worst app ever",
            "description": "I am angry because the help article has a typo. Nothing is broken.",
            "priority": "High",
            "resolution_time_hours": 1,
            "customer_tier": "Free",
            "channel": "Social",
            "ticket_type": "Feedback",
            "adversarial_case": "Angry Trivial Complaint",
        },
    ]
    return pd.DataFrame(records)


def save_adversarial_results(df: pd.DataFrame) -> None:
    """Persist adversarial prediction results."""

    write_csv(df, ADVERSARIAL_RESULTS_PATH)

