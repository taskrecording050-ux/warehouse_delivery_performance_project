"""
Warehouse Delivery Performance Analysis
Mid-level Data Analyst — Logistics Operations

Evaluates on-time delivery rate, average delay, and carrier performance
across 4 warehouses and 3 carriers over 13 weeks to identify the
warehouse-carrier combinations driving the most delays.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# ── Configurable Thresholds ───────────────────────────────────────────────
ONTIME_TARGET    = 0.90   # 90% on-time delivery rate target
DELAY_THRESHOLD  = 2.0    # average delay ceiling in days (delayed shipments only)

DARK_BLUE  = '#1F3864'
MID_BLUE   = '#2E75B6'
GOOD_COLOR = '#2E7D32'
BAD_COLOR  = '#C62828'
WARN_COLOR = '#F9A825'

plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor']   = 'white'


def load_data(path='shipment_data.csv'):
    return pd.read_csv(path)


def overall_summary(df):
    print("=" * 65)
    print("OVERALL SUMMARY")
    print("=" * 65)
    total        = len(df)
    n_ontime     = df['on_time'].sum()
    ontime_rate  = df['on_time'].mean()
    n_delayed    = total - int(n_ontime)
    delayed_df   = df[~df['on_time']]
    avg_delay    = delayed_df['delay_days'].mean()
    max_delay    = df['delay_days'].max()
    total_val    = df['order_value'].sum()
    delayed_val  = delayed_df['order_value'].sum()
    wh_below     = (df.groupby('warehouse')['on_time'].mean() < ONTIME_TARGET).sum()
    carr_below   = (df.groupby('carrier')['on_time'].mean() < ONTIME_TARGET).sum()

    print(f"Total shipments:            {total:,}")
    print(f"On-time deliveries:         {int(n_ontime):,}  ({ontime_rate:.1%})")
    print(f"Delayed shipments:          {n_delayed:,}  ({1-ontime_rate:.1%})")
    print(f"On-time vs target:          {ontime_rate:.1%} vs {ONTIME_TARGET:.0%} target")
    print(f"Avg delay (delayed only):   {avg_delay:.2f} days  (ceiling: {DELAY_THRESHOLD:.1f} days)")
    print(f"Max delay recorded:         {max_delay:.1f} days")
    print(f"Total order value:          ${total_val:,.0f}")
    print(f"Order value at risk (delayed): ${delayed_val:,.0f}")
    print(f"Warehouses below target:    {wh_below}")
    print(f"Carriers below target:      {carr_below}")
    print()


def warehouse_analysis(df):
    print("=" * 65)
    print("WAREHOUSE PERFORMANCE")
    print("=" * 65)
    delayed = df[~df['on_time']]
    agg = df.groupby('warehouse').agg(
        total_shipments=('shipment_id', 'count'),
        on_time_rate=('on_time', 'mean'),
        delayed_shipments=('on_time', lambda x: (~x).sum()),
    ).round(3)
    agg['avg_delay_days'] = delayed.groupby('warehouse')['delay_days'].mean().round(2)
    agg['delayed_order_value'] = delayed.groupby('warehouse')['order_value'].sum().round(0)
    agg = agg.sort_values('on_time_rate', ascending=False)
    print(agg.to_string())
    print()
    return agg


def carrier_analysis(df):
    print("=" * 65)
    print("CARRIER PERFORMANCE")
    print("=" * 65)
    delayed = df[~df['on_time']]
    agg = df.groupby('carrier').agg(
        total_shipments=('shipment_id', 'count'),
        on_time_rate=('on_time', 'mean'),
        delayed_shipments=('on_time', lambda x: (~x).sum()),
    ).round(3)
    agg['avg_delay_days'] = delayed.groupby('carrier')['delay_days'].mean().round(2)
    agg['delayed_order_value'] = delayed.groupby('carrier')['order_value'].sum().round(0)
    agg = agg.sort_values('on_time_rate', ascending=False)
    print(agg.to_string())
    print()
    return agg


def wh_carrier_matrix(df):
    print("=" * 65)
    print("WAREHOUSE x CARRIER PERFORMANCE MATRIX")
    print("=" * 65)
    pivot = df.pivot_table(index='warehouse', columns='carrier',
                           values='on_time', aggfunc='mean').round(3)
    print(pivot.to_string())
    print()

    print("Worst combinations (on-time rate < target):")
    combo = df.groupby(['warehouse', 'carrier']).agg(
        shipments=('shipment_id', 'count'),
        on_time_rate=('on_time', 'mean'),
        avg_delay=('delay_days', 'mean'),
    ).round(3).sort_values('on_time_rate')
    below = combo[combo['on_time_rate'] < ONTIME_TARGET]
    print(below.to_string())
    print()
    return pivot


def delay_distribution(df):
    print("=" * 65)
    print("DELAY DISTRIBUTION (delayed shipments only)")
    print("=" * 65)
    delayed = df[df['delay_days'] > 0]
    bins   = [0, 1, 2, 3, 5, 7, 999]
    labels = ['<1 day', '1-2 days', '2-3 days', '3-5 days', '5-7 days', '7+ days']
    delayed = delayed.copy()
    delayed['delay_band'] = pd.cut(delayed['delay_days'], bins=bins, labels=labels)
    dist = delayed.groupby('delay_band', observed=True).agg(
        shipments=('shipment_id', 'count'),
        pct=('shipment_id', lambda x: len(x) / len(delayed))
    ).round(3)
    print(dist.to_string())
    print()


def weekly_trend(df):
    print("=" * 65)
    print("WEEKLY ON-TIME RATE TREND")
    print("=" * 65)
    weekly = df.groupby('week_number').agg(
        total_shipments=('shipment_id', 'count'),
        on_time_rate=('on_time', 'mean'),
        avg_delay=('delay_days', 'mean'),
    ).round(3)
    print(weekly.to_string())
    print()
    return weekly


# ── Charts ────────────────────────────────────────────────────────────────

def chart_ontime_by_warehouse(wh_agg):
    fig, ax = plt.subplots(figsize=(9, 6))
    wh     = wh_agg.index
    values = wh_agg['on_time_rate']
    colors = [BAD_COLOR if v < ONTIME_TARGET else GOOD_COLOR for v in values]
    bars   = ax.bar(wh, values * 100, color=colors, edgecolor='white', linewidth=1.2)
    ax.axhline(ONTIME_TARGET * 100, color=DARK_BLUE, linestyle='--', linewidth=1.8,
               label=f'Target: {ONTIME_TARGET:.0%}')
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v * 100 + 0.4,
                f'{v:.1%}', ha='center', fontsize=11, fontweight='bold')
    ax.set_title('On-Time Delivery Rate by Warehouse', fontsize=14, fontweight='bold', color=DARK_BLUE)
    ax.set_ylabel('On-Time Rate (%)')
    ax.set_ylim(0, 105)
    ax.legend()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    plt.savefig('chart_ontime_by_warehouse.png', dpi=150)
    plt.close()
    print("Saved: chart_ontime_by_warehouse.png")


def chart_ontime_by_carrier(carr_agg):
    fig, ax = plt.subplots(figsize=(8, 5))
    carriers = carr_agg.index
    values   = carr_agg['on_time_rate']
    colors   = [BAD_COLOR if v < ONTIME_TARGET else GOOD_COLOR for v in values]
    bars = ax.bar(carriers, values * 100, color=colors, edgecolor='white',
                  linewidth=1.2, width=0.5)
    ax.axhline(ONTIME_TARGET * 100, color=DARK_BLUE, linestyle='--', linewidth=1.8,
               label=f'Target: {ONTIME_TARGET:.0%}')
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v * 100 + 0.4,
                f'{v:.1%}', ha='center', fontsize=11, fontweight='bold')
    ax.set_title('On-Time Delivery Rate by Carrier', fontsize=14, fontweight='bold', color=DARK_BLUE)
    ax.set_ylabel('On-Time Rate (%)')
    ax.set_ylim(0, 105)
    ax.legend()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    plt.savefig('chart_ontime_by_carrier.png', dpi=150)
    plt.close()
    print("Saved: chart_ontime_by_carrier.png")


def chart_avg_delay_by_carrier(carr_agg):
    fig, ax = plt.subplots(figsize=(8, 5))
    carriers = carr_agg.index
    values   = carr_agg['avg_delay_days']
    colors   = [BAD_COLOR if v > DELAY_THRESHOLD else GOOD_COLOR for v in values]
    bars = ax.bar(carriers, values, color=colors, edgecolor='white', linewidth=1.2, width=0.5)
    ax.axhline(DELAY_THRESHOLD, color=DARK_BLUE, linestyle='--', linewidth=1.8,
               label=f'Ceiling: {DELAY_THRESHOLD:.1f} days')
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.04,
                f'{v:.2f}d', ha='center', fontsize=11, fontweight='bold')
    ax.set_title('Average Delay by Carrier (Delayed Shipments Only)', fontsize=13,
                 fontweight='bold', color=DARK_BLUE)
    ax.set_ylabel('Average Delay (days)')
    ax.legend()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    plt.savefig('chart_avg_delay_by_carrier.png', dpi=150)
    plt.close()
    print("Saved: chart_avg_delay_by_carrier.png")


def chart_heatmap(df):
    pivot = df.pivot_table(index='warehouse', columns='carrier',
                           values='on_time', aggfunc='mean') * 100
    fig, ax = plt.subplots(figsize=(9, 6))
    im = ax.imshow(pivot.values, cmap='RdYlGn', aspect='auto',
                   vmin=60, vmax=100)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            color = 'white' if val < 75 else 'black'
            ax.text(j, i, f'{val:.1f}%', ha='center', va='center',
                    color=color, fontsize=11, fontweight='bold')
    ax.set_title('On-Time Rate Heatmap — Warehouse x Carrier',
                 fontsize=13, fontweight='bold', color=DARK_BLUE)
    fig.colorbar(im, ax=ax, label='On-Time Rate (%)')
    plt.tight_layout()
    plt.savefig('chart_heatmap_wh_carrier.png', dpi=150)
    plt.close()
    print("Saved: chart_heatmap_wh_carrier.png")


def chart_delay_distribution(df):
    delayed = df[df['delay_days'] > 0]['delay_days']
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.hist(delayed.clip(upper=12), bins=24, color=MID_BLUE, edgecolor='white', alpha=0.85)
    ax.axvline(DELAY_THRESHOLD, color=BAD_COLOR, linestyle='--', linewidth=2,
               label=f'Ceiling: {DELAY_THRESHOLD:.1f} days')
    ax.axvline(delayed.mean(), color=DARK_BLUE, linestyle='-', linewidth=2,
               label=f'Mean: {delayed.mean():.2f} days')
    ax.set_title('Delay Distribution (Delayed Shipments, capped at 12 days)',
                 fontsize=13, fontweight='bold', color=DARK_BLUE)
    ax.set_xlabel('Delay (days)')
    ax.set_ylabel('Shipment Count')
    ax.legend()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    plt.savefig('chart_delay_distribution.png', dpi=150)
    plt.close()
    print("Saved: chart_delay_distribution.png")


def chart_weekly_trend(weekly):
    fig, ax1 = plt.subplots(figsize=(11, 6))
    ax2 = ax1.twinx()
    ax1.bar(weekly.index, weekly['total_shipments'], color='#B3C7E6', alpha=0.8,
            label='Total Shipments')
    ax2.plot(weekly.index, weekly['on_time_rate'] * 100, color=BAD_COLOR,
             marker='o', linewidth=2.5, label='On-Time Rate (%)')
    ax2.axhline(ONTIME_TARGET * 100, color=DARK_BLUE, linestyle='--', linewidth=1.5,
                label=f'Target: {ONTIME_TARGET:.0%}')
    ax1.set_xlabel('Week Number')
    ax1.set_ylabel('Total Shipments', color='#5B7FB5')
    ax2.set_ylabel('On-Time Rate (%)', color=BAD_COLOR)
    ax1.set_title('Weekly Shipment Volume vs On-Time Rate',
                  fontsize=14, fontweight='bold', color=DARK_BLUE)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='lower left')
    plt.tight_layout()
    plt.savefig('chart_weekly_trend.png', dpi=150)
    plt.close()
    print("Saved: chart_weekly_trend.png")


def chart_delayed_value_by_warehouse(wh_agg):
    fig, ax = plt.subplots(figsize=(9, 6))
    sorted_agg = wh_agg.sort_values('delayed_order_value', ascending=True)
    colors = [BAD_COLOR if v < ONTIME_TARGET else WARN_COLOR
              for v in sorted_agg['on_time_rate']]
    bars = ax.barh(sorted_agg.index, sorted_agg['delayed_order_value'],
                   color=colors, edgecolor='white', linewidth=1.2)
    for bar, v in zip(bars, sorted_agg['delayed_order_value']):
        ax.text(v + 1000, bar.get_y() + bar.get_height() / 2,
                f'${v:,.0f}', va='center', fontsize=9, fontweight='bold')
    ax.set_title('Total Delayed Order Value by Warehouse',
                 fontsize=14, fontweight='bold', color=DARK_BLUE)
    ax.set_xlabel('Delayed Order Value ($)')
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f'${v:,.0f}'))
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    plt.savefig('chart_delayed_value_by_warehouse.png', dpi=150)
    plt.close()
    print("Saved: chart_delayed_value_by_warehouse.png")


def main():
    df = load_data()
    overall_summary(df)
    wh_agg   = warehouse_analysis(df)
    carr_agg = carrier_analysis(df)
    wh_carrier_matrix(df)
    delay_distribution(df)
    weekly   = weekly_trend(df)

    chart_ontime_by_warehouse(wh_agg)
    chart_ontime_by_carrier(carr_agg)
    chart_avg_delay_by_carrier(carr_agg)
    chart_heatmap(df)
    chart_delay_distribution(df)
    chart_weekly_trend(weekly)
    chart_delayed_value_by_warehouse(wh_agg)

    print("=" * 65)
    print("Analysis complete. All charts saved.")
    print("=" * 65)


if __name__ == '__main__':
    main()
