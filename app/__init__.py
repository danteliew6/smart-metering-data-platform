"""Smart Metering Data Platform — analytics web application.

A multi-page Dash analytics app over the platform's Gold/Silver tables
(see ``docs/CONTRACT.md`` §4–§6). The data-access layer (``app.data``) is
backend-switchable: a synthetic **mock** backend (default, fully offline) and a
**databricks** backend that reads the live SQL Warehouse. All pure-Python
data/transform logic lives outside the view layer so it is unit-testable.
"""

__all__ = ["__version__"]

__version__ = "0.1.0"
