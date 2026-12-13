"""Aşama 2 · sokak tablosu: Copernicus EMS + OSM'den her yol parçası için özellikler ve etiket.
Model 2 notebook'undaki street_table() ile aynı tanım. Çıktı: cache/{kmaras,izmir}_streets.gpkg
"""
import os, sys
import numpy as np, pandas as pd, geopandas as gpd, osmnx as ox
from shapely.ops import unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get('EARTHQUAKE_DATA', os.path.join(HERE, '..', 'data'))
CACHE = os.path.join(HERE, 'cache'); os.makedirs(CACHE, exist_ok=True)

CITIES = {
    'kmaras': dict(folder='kmaras_monit', prefix='EMSR648_AOI04_GRA_MONIT01_', ver='r1_v1'),
    'izmir': dict(folder='izmir', prefix='EMSR476_AOI01_GRA_PRODUCT_', ver='r1_v2'),
}
FEATS = ['hw_rank', 'length_m', 'oneway', 'n_destroyed_20m', 'n_damaged_20m', 'n_possibly_20m',
         'n_destroyed_50m', 'n_damaged_50m', 'n_possibly_50m', 'dist_destroyed_m', 'dist_any_damage_m', 'damage_per_100m']
HW_RANK = {'motorway': 0, 'trunk': 1, 'primary': 2, 'secondary': 3, 'tertiary': 4, 'unclassified': 5,
           'residential': 6, 'living_street': 7, 'service': 8}


def hw_rank(h):
    h = h[0] if isinstance(h, list) else h
    return HW_RANK.get(str(h).replace('_link', ''), 9)


def load_raw(city):
    c = CITIES[city]
    f = lambda layer: os.path.join(DATA, c['folder'], f"{c['prefix']}{layer}_{c['ver']}.json")
    G = ox.load_graphml(os.path.join(DATA, f'{city}_drive.graphml'))
    return gpd.read_file(f('areaOfInterestA')), gpd.read_file(f('transportationL')), gpd.read_file(f('builtUpP')), G


def street_table(city):
    aoi, roads, blds, G = load_raw(city)
    crs = aoi.estimate_utm_crs()
    Gu = ox.convert.to_undirected(G)
    edges = ox.graph_to_gdfs(Gu, nodes=False).reset_index().to_crs(crs)
    roads, blds = roads.to_crs(crs), blds.to_crs(crs)
    blds = blds[blds.damage_gra != 'No visible damage']
    f = pd.DataFrame(index=edges.index)
    f['hw_rank'] = edges.highway.map(hw_rank)
    f['length_m'] = edges.length
    f['oneway'] = edges.oneway.astype(str).str.lower().isin(['true', '1', 'yes']).astype(int)
    for rad in (20, 50):
        buf = gpd.GeoDataFrame(geometry=edges.buffer(rad), crs=crs)
        for grade, tag in [('Destroyed', 'destroyed'), ('Damaged', 'damaged'), ('Possibly damaged', 'possibly')]:
            j = gpd.sjoin(buf, blds[blds.damage_gra == grade][['geometry']], predicate='contains', how='left')
            f[f'n_{tag}_{rad}m'] = j.groupby(level=0).index_right.count()
    for grade, tag in [('Destroyed', 'destroyed'), (None, 'any_damage')]:
        pts = blds if grade is None else blds[blds.damage_gra == grade]
        if len(pts):
            near = gpd.sjoin_nearest(edges[['geometry']], pts[['geometry']], distance_col='d', how='left')
            f[f'dist_{tag}_m'] = near.groupby(level=0).d.min().clip(upper=500)
        else:
            f[f'dist_{tag}_m'] = 500.0
    f['damage_per_100m'] = (f.n_destroyed_50m + f.n_damaged_50m) / (f.length_m / 100).clip(lower=0.2)
    bad = roads[roads.damage_gra != 'No visible damage']
    zone = unary_union(bad.buffer(15).values)
    f['y'] = ((edges.intersection(zone).length / edges.length.clip(lower=1)) >= 0.3).astype(int)
    out = gpd.GeoDataFrame(pd.concat([edges[['u', 'v', 'key']], edges[['name', 'highway']].astype(str), f.fillna(0)], axis=1),
                           geometry=edges.geometry, crs=crs)
    return out


def get(city):
    p = os.path.join(CACHE, f'{city}_streets.gpkg')
    if not os.path.exists(p):
        street_table(city).to_file(p, driver='GPKG')
    return gpd.read_file(p)


if __name__ == '__main__':
    for city in (sys.argv[1:] or CITIES):
        s = get(city)
        print(f'{city}: {len(s):,} yol parçası, hasarlı {int(s.y.sum())} (%{100 * s.y.mean():.2f})')
