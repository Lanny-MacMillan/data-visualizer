# Data Visualizer

Drop in a table and get the right charts. A Python web app that reads a messy file, works out
what each column is, suggests charts with the reason for each one, and draws whatever you type
in plain English ("average tip by day for smokers", "top 10 countries by population in 2007").
Every chart shows the Python that draws it.

**Live demo: [chart-my-data.streamlit.app](https://chart-my-data.streamlit.app)**

No backend, no database, no AI service. The chart picking and the request parser are plain
Python rules, written and tested by hand.

![Explore page: suggested charts for the Gapminder dataset](docs/explore.png)

## What it does

- **Reads messy files.** CSV, TSV, Excel, Parquet or JSON. It works out the delimiter and text
  encoding, turns `$1,234.50`, `12%`, `1.2k` and `(500)` into numbers, parses dates written as
  text, treats `N/A` and `-` as missing, drops blank rows and fixes blank or duplicate headers.
  Then it lists every fix it made.
- **Profiles every column.** Each one is read as a date, number, category, country, latitude,
  longitude, ID or free text, with missing values, ranges, outliers and a small distribution.
- **Suggests charts.** About a dozen rules turn the profile into ranked charts, each with a
  one-line reason ("The two most related numbers (r = 0.96)").
- **Answers typed requests.** A parser turns a sentence into a chart and says how it read it,
  so you can tell when it guessed wrong. It also offers other ways to draw the same thing.
- **Lets you build by hand.** Pick the chart type and columns yourself.
- **Shows the code.** Every chart has a Code button with runnable pandas + Plotly Express, and
  an HTML download of the interactive chart.

Uploads stay in memory for the visit. Nothing is written to disk.

## Typed requests

![Ask page: "top 10 countries by population in 2007"](docs/ask.png)

The parser reads a request in four passes:

1. **Fixed phrases**: "over time", "how many", "colored by", "relationship between", "top 10"
2. **Column names**: allows plurals, prefixes ("pop" in "population"), single words of longer
   names ("bill" for `total_bill`), joined words ("per capita" for `gdpPercap`), swapped
   letters ("dya") and a few synonyms ("gender" for `sex`)
3. **Values inside columns**: "Sunday" becomes `day == "Sun"`, "in Asia" becomes
   `continent == "Asia"`, "for non-smokers" becomes `smoker == "No"`
4. **Keywords**: averages and totals, "by" / "per", "vs", chart types, time grains, years

The pieces are then put together into a chart. Some requests it understands:

| Request | Read as |
| --- | --- |
| average tip by day for smokers | Average tip, grouped by day, only where smoker is Yes, as a bar chart |
| tip vs total bill colored by time | Tip against total_bill, colored by time, as a scatter plot |
| dinner vs lunch total bill | total_bill, grouped by time, as a bar chart |
| bottom 5 countries by life expectancy | Average lifeExp, grouped by country, bottom 5, in 2007, as a bar chart |
| life expectancy in China | Average lifeExp, over year, only where country is China, as a line chart |
| trips by weekday and hour | Average trips, by weekday and hour, as a heatmap |
| trips by weekday and hour in 3d | Average trips, by weekday and hour, as a 3D surface |
| map of gdp in 1977 | Average gdpPercap, for each country, in 1977, as a world map |

If nothing matches, it says which columns exist and suggests close spellings. The test suite
has 54 requests across seven datasets.

## Show the code

![The code behind a chart](docs/code.png)

The code isn't written separately from the chart. While the app prepares a chart's data, each
step is recorded together with its line of pandas, so the code shown is the code that ran. A
test runs the generated code for every suggestion on every sample and checks it draws exactly
the same data as the app.

## How charts are picked

| The data has | Suggested chart |
| --- | --- |
| dates and a number | line over time, rolled up to a sensible period |
| timestamps with hours | weekday by hour heatmap, and the same week as a 3D surface |
| a category and a number | sorted bar of the top 15, the rest grouped as "Other" |
| a few groups adding up to a total | donut |
| two related numbers | scatter, with the correlation in the reason |
| three or more numbers | 3D scatter and a correlation matrix |
| a number and a category | box plot |
| nested categories (country inside continent) | treemap |
| two categories | heatmap |
| latitude and longitude | point map |
| country names or codes | world map |
| compass directions | polar bar chart |

A few rules keep charts honest:

- **Totals vs averages.** Columns like sales, trips or population are added up; prices, rates
  and averages are averaged. A bar of averages is never summed.
- **Panel data.** When the data has one row per country per year, bar charts and maps use the
  latest year instead of adding up 50 years of population.
- **No pie with 40 slices.** Donuts only appear for six groups or fewer, and only for totals.
- **Ordered labels stay in order.** Bins like "0-1", "1-2", "10+" aren't sorted by size.
- **Big data stays fast.** Scatter plots draw a random 50,000 points at most (5,000 in 3D) and
  say so. Totals and averages always use every row.
- **Busy dates roll up.** Individual orders become weekly totals so the line shows a trend.

![NYC taxi data: daily trips and the busiest hours of the week](docs/taxi.png)

## Sample datasets

| Sample | What it shows off |
| --- | --- |
| World development (Gapminder) | world map, treemap, panel data |
| NYC taxi trips by hour | weekday by hour heatmap and 3D surface, 17,500 rows. Built by my [pipeline-dashboard](https://github.com/Lanny-MacMillan/pipeline-dashboard) project from 93 million raw trips |
| NYC taxi pickups by zone | borough and zone treemap |
| Messy sales export | the file cleanup (made-up data, see `scripts/make_sales_sample.py`) |
| Restaurant tips | categories, filters, comparisons |
| Tech stock prices | several series on one line |
| Iris flowers | strongly related numbers, 3D |
| Montreal car sharing | point map |
| Wind directions | polar chart |

Add `?sample=taxi` (or any sample key) to the URL to open a specific dataset.

![Profile page for the messy sales file, with the cleanup list](docs/profile.png)

## Tech

- **Python 3.12** with [uv](https://docs.astral.sh/uv/)
- **pandas** for loading, cleaning and aggregating
- **Plotly Express** for charts
- **Streamlit** for the app
- **pytest** and **ruff**, with GitHub Actions running both on every push

## Project layout

```
app.py                     Streamlit entry point
src/data_visualizer/
    load.py                file reading and cleanup
    profile.py             column roles and stats
    spec.py                ChartSpec: a chart described as data
    suggest.py             chart suggestion rules
    vocab.py               words the parser knows, and fuzzy name matching
    ask.py                 typed request -> ChartSpec
    views.py               "read as" text, other views, example requests
    render.py              ChartSpec -> Plotly figure, recording each step
    codegen.py             ChartSpec -> runnable Python
    samples.py             built-in datasets
    theme.py               dark theme for the page and charts
    ui/                    the four pages and shared pieces
tests/                     227 tests, including a smoke test of every page with every sample
scripts/                   sample data generator, keep-awake script
```

The analysis code never imports Streamlit, so it can be tested and reused on its own.

## Run it locally

```bash
uv sync
uv run streamlit run app.py
uv run pytest
```

## Data credits

Gapminder, tips, iris, stocks, car share and wind data come bundled with
[Plotly Express](https://plotly.com/python-api-reference/generated/plotly.express.data.html).
Taxi data from the [NYC Taxi & Limousine Commission](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page),
weather from [Open-Meteo](https://open-meteo.com/) (CC BY 4.0).
