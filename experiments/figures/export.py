"""Write the vector and raster copies directly from the same figure."""


def save_figure(fig, output, name):
    fig.savefig(output / f"{name}.pdf")
    fig.savefig(output / f"{name}.png", dpi=300)
