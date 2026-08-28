# Data-quality findings

Issues found on the raw extracts, before cleaning:

## sales_daily
- rows: 131,037
- exact duplicate rows: 522
- missing values by column: {'revenue': 1972, 'unit_price': 1057}

## sku_master
- rows: 204
- exact duplicate rows: 4
- duplicate sku_id rows: 4
- category label variants seen: ['BEDDING', 'Bedding', 'DECOR', 'Decor', 'FURNISHINGS', 'Furnishings', 'KITCHEN & DINING', 'Kitchen & Dining', 'LIGHTING', 'Lighting', 'Small Appliances']

## calendar
- rows: 731
- exact duplicate rows: 0
- missing values by column: {'promo_event': 659}
- season label variants seen: ['Fall', 'Spring', 'Summer', 'Winter', 'fall', 'spring', 'summer', 'winter']

## inventory_snapshots
- rows: 18,754
- exact duplicate rows: 0
- missing values by column: {'lead_time_days': 188}
- negative on_hand_units rows: 45

# How each issue was handled

See the clean_* functions in src/pipeline.py for the fix behind each item above.

# Output

data/processed/analysis_ready.parquet: 130,515 rows, 20 columns, one row per (date, sku_id).
