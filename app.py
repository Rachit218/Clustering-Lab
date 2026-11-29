import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from study import GEOMETRIES, METHODS, run_sweep

COLORS = dict(zip(METHODS, ("#2463a1", "#a65120", "#007d71", "#88538b")))
SEED_TEXT = "Each point averages matched seeds. Bands show ±1 sample standard deviation."

st.set_page_config(page_title="Clustering Lab", page_icon="📊", layout="wide")
st.title("Clustering Lab")
st.write("Compare how four HW3 algorithms respond to cluster shape, noise dimensions and sample size.")


@st.cache_data(max_entries=12, show_spinner="Running clustering experiments…")
def simulate(settings, repetitions, eps_quantile, cf_ratio, memory):
    return run_sweep(settings, range(1, repetitions + 1), eps_quantile, cf_ratio, memory)


def make_axes(y_label, x_label):
    fig, ax = plt.subplots(figsize=(6.4, 3.6), layout="constrained")
    ax.set(xlabel=x_label, ylabel=y_label)
    ax.grid(axis="y", alpha=.2)
    ax.spines[["top", "right"]].set_visible(False)
    return fig, ax


def plot_curve(ax, frame, x, y, label, color, linestyle="-"):
    grouped = frame.groupby(x)[y]
    avg, sd = grouped.mean(), grouped.std()
    ax.plot(avg.index, avg, "o", ms=4, linestyle=linestyle, color=color, label=label)
    ax.fill_between(avg.index, avg - sd, avg + sd, color=color, alpha=.09)


def show_plot(fig):
    st.pyplot(fig)
    plt.close(fig)


mode = st.sidebar.radio("Experiment", ("Geometry", "Dimensions & PCA", "Sample size"))
with st.sidebar.form(f"controls_{mode}"):
    if mode == "Sample size":
        geometry = "Blobs"
    else:
        geometry = st.selectbox("Data geometry", GEOMETRIES,
                                index=1 if mode == "Geometry" else 0)
    if mode == "Geometry":
        n = st.select_slider("Points", (120, 240, 400, 600), value=240)
    elif mode == "Dimensions & PCA":
        n = st.select_slider("Points", (120, 240, 400), value=240)
        noise = st.slider("Noise feature standard deviation", .1, 3., 1., .1)
    repetitions = st.select_slider("Random seeds", (3, 5, 10), value=5)
    with st.expander("Algorithm settings"):
        eps_quantile = st.slider("DBSCAN neighbor distance quantile", .5, .99, .90, .01)
        cf_ratio = st.slider("CF radius / median pair distance", .05, .50, .18, .01)
    st.form_submit_button("Run experiment", type="primary")

if mode == "Geometry":
    st.header("Cluster geometry")
    settings = ((geometry, n, 2, 1., False),)
elif mode == "Dimensions & PCA":
    st.header("Dimensions and PCA")
    dimensions = (2, 8, 32, 64, 128)
    settings = tuple((geometry, n, d, noise, pca) for d in dimensions for pca in (False, True))
else:
    st.header("Runtime and memory")
    settings = tuple((geometry, size, 8, 1., False) for size in (100, 200, 400, 800))

data, (coordinates, truth, labels) = simulate(
    settings, repetitions, eps_quantile, cf_ratio, mode == "Sample size"
)

if mode == "Geometry":
    st.caption(f"{geometry} · {n} points per dataset · {repetitions} seeds. "
               "Scatterplots use seed 1. Cluster IDs are arbitrary and colors can swap between panels.")
    fig, axes = plt.subplots(1, 5, figsize=(13, 3.2), sharex=True, sharey=True, layout="constrained")
    for ax, (name, pred) in zip(axes, [("Ground truth", truth), *labels.items()]):
        for group in np.unique(pred):
            mask = pred == group
            color = "#888888" if group == -1 else plt.get_cmap("tab10")(int(group) % 10)
            ax.scatter(*coordinates[mask].T, c=[color], s=10, alpha=.75,
                       marker="x" if group == -1 else "o")
        ax.set_title(name, fontsize=10)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([])
        ax.set_yticks([])
    show_plot(fig)
    table_columns = ["method", "ari", "coverage", "nmi_assigned", "clusters", "cf_count"]
elif mode == "Dimensions & PCA":
    st.caption("Two signal coordinates plus independent Gaussian noise features. "
               "PCA keeps two components. " + SEED_TEXT)
    left, right = st.columns(2)
    with left:
        fig, ax = make_axes("Adjusted Rand index", "Input dimensions")
        for (method, representation), group in data.groupby(["method", "representation"]):
            plot_curve(ax, group, "dimensions", "ari", f"{method} · {representation}",
                       COLORS[method], "--" if representation == "PCA (2D)" else "-")
        ax.set_xscale("log", base=2)
        ax.set_xticks(dimensions, [str(d) for d in dimensions])
        ax.legend(fontsize=7, ncols=2)
        show_plot(fig)
    with right:
        fig, ax = make_axes("Pair distance CV", "Input dimensions")
        one_method = data[data.method == METHODS[0]]
        for rep, color in (("Raw", "#434c5e"), ("PCA (2D)", "#a65120")):
            plot_curve(ax, one_method[one_method.representation == rep], "dimensions",
                       "fit_distance_cv", rep, color)
        ax.set_xscale("log", base=2)
        ax.set_xticks(dimensions, [str(d) for d in dimensions])
        ax.legend(fontsize=8)
        show_plot(fig)
    table_columns = ["dimensions", "representation", "method", "ari", "coverage",
                     "fit_distance_cv", "explained_variance", "pca_ms"]
else:
    st.caption("Eight input features, including six noise features. " + SEED_TEXT)
    columns = st.columns(2)
    for column, metric, label in zip(columns, ["fit_ms", "peak_mib"],
                                    ["Fit time (ms)", "Peak traced allocation (MiB)"]):
        with column:
            fig, ax = make_axes(label, "Points")
            for method, group in data.groupby("method"):
                plot_curve(ax, group, "n", metric, method, COLORS[method])
            ax.set_xscale("log", base=2)
            ax.set_xticks([100, 200, 400, 800], ["100", "200", "400", "800"])
            ax.set_ylim(bottom=0)
            ax.legend(fontsize=8)
            show_plot(fig)
    st.caption("Fit time excludes dataset generation, PCA, threshold estimation and scoring. "
               "Memory is measured in a second fit with tracemalloc and covers traced allocations.")
    table_columns = ["n", "method", "fit_ms", "peak_mib", "ari", "coverage", "cf_count"]

keys = [col for col in ("dimensions", "representation", "n", "method") if col in table_columns]
metrics = [col for col in table_columns if col not in keys]
grouped = data.groupby(keys)[metrics]
column_titles = dict(ari="Adjusted Rand", coverage="Coverage", nmi_assigned="NMI on assigned points",
                     clusters="Clusters", cf_count="CF summaries", fit_distance_cv="Distance CV",
                     explained_variance="Variance retained", pca_ms="PCA (ms)", fit_ms="Fit (ms)",
                     peak_mib="Traced peak (MiB)", n="Points", method="Algorithm",
                     dimensions="Dimensions", representation="Representation")
mean_tab, sd_tab = st.tabs(["Average across seeds", "Standard deviation across seeds"])
for tab, summary in [(mean_tab, grouped.mean()), (sd_tab, grouped.std())]:
    tab.dataframe(summary.reset_index().round(3).rename(columns=column_titles),
                  hide_index=True, use_container_width=True)
st.download_button("Download runs (CSV)", data.to_csv(index=False),
                   "clustering-runs.csv", "text/csv")

with st.expander("How to read the metrics"):
    st.write("Adjusted Rand index measures agreement with the simulated labels and corrects "
             "for chance. A value of 1 is perfect agreement. Each DBSCAN noise point counts "
             "as a singleton in the full-data ARI. Coverage is the fraction assigned to a "
             "cluster. NMI on assigned points measures only the retained assignments.")
    st.write("Distance CV is the standard deviation divided by the mean of sampled pair "
             "distances. Smaller values indicate that distances are relatively more alike. "
             "PCA keeps the two greatest-variance directions. High-variance noise can dominate them.")
    st.write("BIRCH-style CF compresses points into a flat list of radius-constrained summaries, "
             "then clusters their centers with K-means.")
