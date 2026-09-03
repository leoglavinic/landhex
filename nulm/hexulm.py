"""
This module generates uniform landscapes on IGEO7 (ISEA7H grid with Z7 index).
"""

def aligned_checkerboard(gdf, z7string='z7string'):
    """Populate an IGEO7 dataframe with three landscape classes (0, 1, 2) in a hexagon-friendly 'checkerboard' pattern.

    Args:
        gdf (geopandas.GeoDataFrame): The GeoDataFrame to colour.
        z7string (str): Name of the GeoDataFrame column containing the z7string representation of each cell in IGEO7.

    Returns:
        geopandas.GeoDataFrame: Copy of gdf with an appended 'class' column containing 0, 1, or 2.
    """
    result = gdf.copy()
    result['class'] = result[z7string].apply(lambda s: sum(int(d) for d in s) % 3)
    return result

def aligned_rings(gdf, start_index, n_rings, n_classes, width, start_format='z7string'):
    pass

def aligned_stripes(gdf, n_classes, width):
    pass

def unaligned_rings(gdf, start_index, n_rings, n_classes, width, start_format='z7string'):
    pass

def unaligned_stripes(gdf, n_classes, width):
    pass