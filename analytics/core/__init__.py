"""Pure-Python analytical core (numpy/pandas only -- no PySpark).

Every function here operates on plain Python / numpy / pandas inputs so it can
be exercised deterministically in unit tests without a Spark session. The Spark
Gold jobs in ``analytics.jobs`` are thin wrappers that pull Silver data per
partition into pandas and delegate the math to these functions.
"""
