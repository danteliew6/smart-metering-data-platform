-- Cost attribution (1/3): TOTAL smart-metering Databricks cost over a window.
--
-- Prices system.billing.usage against system.billing.list_prices within the
-- price effective window and sums to a single number. Bind :start and :end as
-- DATE strings (YYYY-MM-DD); both bounds are inclusive (BETWEEN).
--
-- NOTE: system.billing is NOT real-time (usage rows lag hours / up to a day).
-- For the app's "previous-day cost" use the logged gold_cost_attribution_daily
-- snapshot table instead of this live query (see README.md).
WITH priced AS (
  SELECT
    u.usage_date,
    u.sku_name,
    u.custom_tags['use_case'] AS use_case,
    u.custom_tags['layer']    AS layer,
    u.usage_quantity,
    u.usage_unit,
    u.usage_quantity * lp.pricing.default AS cost_usd
  FROM system.billing.usage u
  LEFT JOIN system.billing.list_prices lp
    ON u.sku_name = lp.sku_name
   AND u.usage_unit = lp.usage_unit
   AND u.usage_end_time >= lp.price_start_time
   AND u.usage_end_time <  COALESCE(lp.price_end_time, TIMESTAMP '2999-01-01')
  WHERE u.custom_tags['project'] = 'smart-metering'
    AND u.usage_date BETWEEN :start AND :end
)
SELECT ROUND(SUM(cost_usd), 2) AS total_usd
FROM priced;
