-- Cost attribution (2/3): cost BY use_case over a window.
--
-- Same priced CTE as total.sql, grouped by the use_case custom tag. Untagged
-- usage (no use_case tag) collapses to '(untagged)'. Bind :start and :end as
-- inclusive DATE strings (YYYY-MM-DD).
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
SELECT
  COALESCE(use_case, '(untagged)') AS use_case,
  ROUND(SUM(cost_usd), 2)          AS cost_usd,
  ROUND(SUM(usage_quantity), 2)    AS dbu
FROM priced
GROUP BY ALL
ORDER BY cost_usd DESC;
