"""Chart specs on the tips sample that cover every chart kind."""

from data_visualizer.spec import ChartSpec, Kind

TIPS_SPECS = [
    ChartSpec(Kind.BAR, x="day", y=("tip",), agg="mean"),
    ChartSpec(Kind.BAR, x="size"),
    ChartSpec(Kind.LINE, x="size", y=("tip",), agg="mean"),
    ChartSpec(Kind.SCATTER, x="total_bill", y=("tip",), color="time", size="size"),
    ChartSpec(Kind.SCATTER3D, x="total_bill", y=("tip",), z="size", color="day"),
    ChartSpec(Kind.HISTOGRAM, x="tip", color="sex"),
    ChartSpec(Kind.BOX, x="day", y=("tip",)),
    ChartSpec(Kind.VIOLIN, x="day", y=("tip",)),
    ChartSpec(Kind.HEATMAP, dims=("day", "time")),
    ChartSpec(Kind.HEATMAP, dims=("day", "time"), y=("tip",), agg="mean"),
    ChartSpec(Kind.SURFACE, dims=("day", "time"), y=("tip",), agg="mean"),
    ChartSpec(Kind.CORR, dims=("total_bill", "tip", "size")),
    ChartSpec(Kind.TREEMAP, dims=("day", "time"), y=("total_bill",), agg="sum"),
    ChartSpec(Kind.SUNBURST, dims=("sex", "smoker")),
    ChartSpec(Kind.DONUT, x="day", y=("tip",), agg="sum"),
    ChartSpec(Kind.POLAR, x="day", y=("tip",), agg="sum", color="sex"),
]
