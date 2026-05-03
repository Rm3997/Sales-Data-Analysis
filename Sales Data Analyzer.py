"""
================================================
  SALES DATA ANALYSIS — Mini Project
  Tools: NumPy, Pandas
  ধাপ ১: Data তৈরি
  ধাপ ২: Data Cleaning
  ধাপ ৩: Analysis & Insights
  ধাপ ৪: Summary Report
================================================
"""

import numpy as np
import pandas as pd

np.random.seed(42)

# ─────────────────────────────────────────────
# ধাপ ১: Fake Sales Data তৈরি করা (NumPy দিয়ে)
# ─────────────────────────────────────────────
print("=" * 55)
print("  SALES DATA ANALYSIS — Mini Project")
print("=" * 55)

n = 500  # ৫০০ টা transaction

products   = ["Laptop", "Phone", "Tablet", "Headphone", "Charger"]
categories = ["Electronics", "Electronics", "Electronics", "Accessories", "Accessories"]
regions    = ["Dhaka", "Chittagong", "Sylhet", "Rajshahi", "Khulna"]
months     = pd.date_range("2024-01-01", periods=12, freq="MS")

product_idx  = np.random.randint(0, 5, n)
region_idx   = np.random.randint(0, 5, n)
month_idx    = np.random.randint(0, 12, n)

# price: product-ভেদে আলাদা range
base_prices = {"Laptop": 65000, "Phone": 30000, "Tablet": 25000,
               "Headphone": 3500, "Charger": 800}
price_noise = {"Laptop": 15000, "Phone": 8000, "Tablet": 6000,
               "Headphone": 1000, "Charger": 200}

product_names = np.array(products)[product_idx]
prices = np.array([
    int(base_prices[p] + np.random.uniform(-price_noise[p], price_noise[p]))
    for p in product_names
])

quantity   = np.random.randint(1, 6, n)
discount   = np.random.choice([0, 5, 10, 15, 20], n, p=[0.4, 0.2, 0.2, 0.1, 0.1])
sale_dates = months[month_idx]

# ইচ্ছাকৃতভাবে কিছু dirty data যোগ করছি (cleaning practice-এর জন্য)
prices_dirty = prices.copy().astype(float)
prices_dirty[np.random.choice(n, 15, replace=False)] = np.nan   # 15টা NaN
prices_dirty[np.random.choice(n, 5,  replace=False)] = -999     # 5টা invalid

df = pd.DataFrame({
    "date":      sale_dates,
    "product":   product_names,
    "category":  np.array(categories)[product_idx],
    "region":    np.array(regions)[region_idx],
    "price":     prices_dirty,
    "quantity":  quantity,
    "discount":  discount,
})

print(f"\n[১] Raw Data তৈরি হয়েছে — {len(df)} rows, {df.shape[1]} columns")
print(df.head(6).to_string(index=False))

# ─────────────────────────────────────────────
# ধাপ ২: Data Cleaning
# ─────────────────────────────────────────────
print("\n" + "─" * 55)
print("  ধাপ ২ — Data Cleaning")
print("─" * 55)

print(f"\nNaN count (price): {df['price'].isna().sum()}")
print(f"Invalid prices (<0): {(df['price'] < 0).sum()}")

# invalid মান সরাও (-999 → NaN)
df['price'] = df['price'].where(df['price'] > 0, np.nan)

# NaN → product-wise median দিয়ে fill করো
df['price'] = df.groupby('product')['price'].transform(
    lambda x: x.fillna(x.median())
)

# dtype optimize করো
df['product']  = df['product'].astype('category')
df['category'] = df['category'].astype('category')
df['region']   = df['region'].astype('category')
df['discount'] = df['discount'].astype('int8')
df['quantity'] = df['quantity'].astype('int8')
df['price']    = df['price'].astype('float32')

print(f"Cleaning-এর পরে NaN count: {df.isna().sum().sum()}")
print(f"Memory (after optimize): {df.memory_usage(deep=True).sum() / 1024:.1f} KB")

# নতুন columns বানাও (NumPy vectorized)
df['revenue']       = (df['price'] * df['quantity']).astype('float32')
df['discount_amt']  = (df['revenue'] * df['discount'] / 100).astype('float32')
df['net_revenue']   = (df['revenue'] - df['discount_amt']).astype('float32')
df['month']         = df['date'].dt.month
df['month_name']    = df['date'].dt.strftime('%b')

print("\n[2] Cleaned DataFrame (প্রথম ৫ rows):")
print(df[['product','region','price','quantity','discount','net_revenue']].head(5).to_string(index=False))

# ─────────────────────────────────────────────
# ধাপ ৩: Analysis — ৬টি প্রশ্নের উত্তর
# ─────────────────────────────────────────────
print("\n" + "─" * 55)
print("  ধাপ ৩ — Analysis & Insights")
print("─" * 55)

# প্রশ্ন ১: মোট revenue কত?
total_rev     = df['net_revenue'].sum()
total_orders  = len(df)
avg_order_val = df['net_revenue'].mean()
print(f"\n[Q1] মোট Net Revenue : ৳{total_rev:>12,.0f}")
print(f"     মোট Orders      : {total_orders:>5}")
print(f"     Average Order   : ৳{avg_order_val:>8,.0f}")

# প্রশ্ন ২: কোন product সবচেয়ে বেশি বিক্রি?
print("\n[Q2] Product-wise Revenue:")
prod_rev = (
    df.groupby('product', observed=True)['net_revenue']
    .agg(total='sum', orders='count', avg='mean')
    .sort_values('total', ascending=False)
)
prod_rev['total'] = prod_rev['total'].map('৳{:,.0f}'.format)
prod_rev['avg']   = prod_rev['avg'].map('৳{:,.0f}'.format)
print(prod_rev.to_string())

# প্রশ্ন ৩: কোন region সবচেয়ে ভালো?
print("\n[Q3] Region-wise Performance:")
region_stats = (
    df.groupby('region', observed=True)
    .agg(
        revenue    = ('net_revenue', 'sum'),
        orders     = ('net_revenue', 'count'),
        avg_sale   = ('net_revenue', 'mean'),
        avg_disc   = ('discount', 'mean'),
    )
    .sort_values('revenue', ascending=False)
)
region_stats['revenue']  = region_stats['revenue'].map('৳{:,.0f}'.format)
region_stats['avg_sale'] = region_stats['avg_sale'].map('৳{:,.0f}'.format)
region_stats['avg_disc'] = region_stats['avg_disc'].map('{:.1f}%'.format)
print(region_stats.to_string())

# প্রশ্ন ৪: Monthly trend কেমন?
print("\n[Q4] Monthly Revenue Trend:")
monthly = (
    df.groupby('month', observed=True)['net_revenue']
    .sum()
    .reset_index()
)
monthly.columns = ['month', 'revenue']
month_labels = ['Jan','Feb','Mar','Apr','May','Jun',
                'Jul','Aug','Sep','Oct','Nov','Dec']
monthly['month_name'] = monthly['month'].apply(lambda x: month_labels[x-1])
max_rev = monthly['revenue'].max()
for _, row in monthly.iterrows():
    bar_len = int(row['revenue'] / max_rev * 28)
    bar = '█' * bar_len
    print(f"  {row['month_name']:>3}  {bar:<28}  ৳{row['revenue']:>9,.0f}")

# প্রশ্ন ৫: Discount-এর প্রভাব কী?
print("\n[Q5] Discount vs Avg Net Revenue:")
disc_impact = (
    df.groupby('discount')['net_revenue']
    .agg(avg='mean', count='count')
    .reset_index()
)
for _, row in disc_impact.iterrows():
    print(f"  Discount {int(row['discount']):>2}%  →  Avg ৳{row['avg']:>9,.0f}  ({int(row['count'])} orders)")

# প্রশ্ন ৬: Category breakdown
print("\n[Q6] Category-wise Share:")
cat_rev = df.groupby('category', observed=True)['net_revenue'].sum()
total   = cat_rev.sum()
for cat, rev in cat_rev.sort_values(ascending=False).items():
    pct = rev / total * 100
    print(f"  {cat:<15} ৳{rev:>12,.0f}   ({pct:.1f}%)")

# ─────────────────────────────────────────────
# ধাপ ৪: NumPy Statistics Deep Dive
# ─────────────────────────────────────────────
print("\n" + "─" * 55)
print("  ধাপ ৪ — NumPy Statistics")
print("─" * 55)

rev_arr = df['net_revenue'].values   # numpy array-এ convert

print(f"\n  Mean      : ৳{np.mean(rev_arr):>10,.2f}")
print(f"  Median    : ৳{np.median(rev_arr):>10,.2f}")
print(f"  Std Dev   : ৳{np.std(rev_arr):>10,.2f}")
print(f"  Min       : ৳{np.min(rev_arr):>10,.2f}")
print(f"  Max       : ৳{np.max(rev_arr):>10,.2f}")
print(f"  25th pct  : ৳{np.percentile(rev_arr, 25):>10,.2f}")
print(f"  75th pct  : ৳{np.percentile(rev_arr, 75):>10,.2f}")
print(f"  90th pct  : ৳{np.percentile(rev_arr, 90):>10,.2f}")

# Top 10% orders (high-value customers)
threshold  = np.percentile(rev_arr, 90)
top_orders = df[df['net_revenue'] >= threshold]
print(f"\n  Top 10% orders (≥ ৳{threshold:,.0f}):")
print(f"  Count   : {len(top_orders)}")
print(f"  Revenue : ৳{top_orders['net_revenue'].sum():,.0f}  ({top_orders['net_revenue'].sum()/total_rev*100:.1f}% of total)")

# Correlation: quantity vs revenue
corr = np.corrcoef(df['quantity'].values, df['net_revenue'].values)[0, 1]
print(f"\n  Quantity ↔ Revenue correlation: {corr:.3f}")

# ─────────────────────────────────────────────
# ধাপ ৫: Final Summary
# ─────────────────────────────────────────────
print("\n" + "=" * 55)
print("  FINAL BUSINESS INSIGHTS")
print("=" * 55)

best_product = df.groupby('product', observed=True)['net_revenue'].sum().idxmax()
best_region  = df.groupby('region',  observed=True)['net_revenue'].sum().idxmax()
best_month_n = monthly.loc[monthly['revenue'].idxmax(), 'month_name']
best_month_r = monthly['revenue'].max()
worst_region = df.groupby('region', observed=True)['net_revenue'].sum().idxmin()

print(f"""
  1. সর্বোচ্চ বিক্রি হওয়া product : {best_product}
  2. সেরা performing region       : {best_region}
  3. সবচেয়ে দুর্বল region         : {worst_region}
  4. সবচেয়ে ভালো মাস              : {best_month_n}  (৳{best_month_r:,.0f})
  5. Top 10% orders contribute    : {top_orders['net_revenue'].sum()/total_rev*100:.1f}% revenue
  6. Electronics-এর market share  : {cat_rev.get('Electronics', 0)/total*100:.1f}%

  মোট Net Revenue: ৳{total_rev:,.0f}
""")

print("=" * 55)
print("  Analysis Complete!")
print("=" * 55)
