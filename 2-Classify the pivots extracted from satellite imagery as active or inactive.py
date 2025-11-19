from shapely.geometry import Point, box
from pyproj import Transformer
from shapely.ops import transform
from shapely.ops import unary_union
import geopandas as gpd
import rasterio
import numpy as np
from rasterio.mask import mask
from tqdm import tqdm
from functools import lru_cache
output_commom_path_dir = "/Users/huibin/Projects/Ukraine-mapping/乌克兰喷灌科研制图/7-pivot活跃性分类/2021-rawdata/"
#2011 0.3 0.35 650  #2012 0.3 0.35 650  #2013 0.3 0.35 650  #2014 0.3 0.35 700 #2015 0.3 0.38 600
#2016 0.3 0.38 600  #2017 0.3 0.38 600  #2018 0.3 0.38 650  #2019 0.3 0.38 650 #2020 0.3 0.38 750
#2021 0.38 0.41 600  #2022 0.3 0.38 750  #2023 0.3 0.42 600  #2024 0.3 0.38 600 #2025 0.3 0.41 600
ndvi_threshold = 0.38  # 代表了种植区的ndvi
green_dominance_threshold = 0.41  # 代表了种植区的绿色主导性】
grey_threshold = 600  # 代表了种植区的绿色亮度
scale = 1
#cpis_shp_path = output_commom_path_dir + "landsat_result_shp_2025.shp"
#four_band_raster_path = output_commom_path_dir + "lco8_2025_3_8_month_greenest.tif"
four_band_raster_path = '/Users/huibin/BaiduNetDisk/资料A_科研/001-博后研究管理/5-农田-乌克兰喷灌设施指数/遥感数据和结果/2-landsat greenest-tiff/2021_3_8_month_greenest.tif'
cpis_shp_path =  "/Users/huibin/BaiduNetDisk/资料A_科研/001-博后研究管理/5-农田-乌克兰喷灌设施指数/遥感数据和结果/3-pivot irrigation results-shp/lco8_2021_3_8_month_result_merged_400_1110m.shp"
output_shp_name = "2021_活跃分区分类.shp"

herson_shp_path = output_commom_path_dir + "Kherson裁剪后的研究区域.shp"
crimea_shp_path = output_commom_path_dir + "Crimea裁剪后的研究区域.shp"

# 定义函数：根据中心点和半径生成圆形
@lru_cache(maxsize=128)
def create_circle_geometry(center_x, center_y, radius):
    return Point(center_x, center_y).buffer(radius)

# 定义函数：获取最大内接正方形
@lru_cache(maxsize=128)
def get_max_inscribed_square(circle_geom):
    """
        计算圆的最大内接正方形
        :param circle_geom: shapely.geometry.Point.buffer 生成的圆形几何对象
        :return: 最大内接正方形的 shapely.geometry.Polygon 对象
        """

    minx, miny, maxx, maxy = circle_geom.bounds
    # 圆心坐标
    x_c = (minx + maxx) / 2
    y_c = (miny + maxy) / 2
    # 最小外接正方形边长
    L_outer = maxx - minx
    # 最大内接正方形边长
    L_inner = L_outer / (2 ** 0.5)
    # 偏移量
    delta = L_inner / 2
    # 获取最大内接正方形
    return box(x_c - delta, y_c - delta, x_c + delta, y_c + delta)

# Caching 投影转换结果，避免重复计算
@lru_cache(maxsize=128)
def reproject_geometry(geometry, src_crs, dst_crs):
    """
    将几何对象从一个坐标系重新投影到另一个坐标系
    :param geometry: shapely 几何对象
    :param src_crs: 源坐标系，例如 'EPSG:3857'
    :param dst_crs: 目标坐标系，例如 'EPSG:4326'
    :return: 投影后的几何对象
    """
    transformer = Transformer.from_crs(src_crs, dst_crs, always_xy=True)
    return transform(transformer.transform, geometry)

@lru_cache(maxsize=128)
def calculate_raster_mean(raster, geometry):
    """
    计算给定几何范围内多波段影像的每个波段均值
    :param raster: rasterio 的影像对象
    :param geometry: shapely.geometry 对象（例如 inner_square）
    :return: 每个波段的均值 (list) 或 None (无有效数据时)
    """
    try:
        # 将几何对象转换为 GeoJSON 格式
        geometry_geojson = [geometry.__geo_interface__]
        # 使用 mask 裁剪影像
        out_image, out_transform = mask(raster, geometry_geojson, crop=True)
        # 计算每个波段的均值，忽略 NoData 值
        means = [np.nanmean(np.where(band_data == raster.nodata, np.nan, band_data)) for band_data in out_image]
        return means
    except ValueError as e:
        if "Input shapes do not overlap raster" in str(e):
            print("输入几何与影像没有交集！")
        return None

# @@主处理函数@@
def process_cpis_activity(herson_shp, crimea_shp, cpis_shp, four_band_raster, output_shp_path):
    # 加载两个区域的矢量数据
    herson_region = gpd.read_file(herson_shp)
    crimea_region = gpd.read_file(crimea_shp)
    # 合并区域的几何图形，只需要计算一次
    herson_union = unary_union(herson_region.geometry)
    crimea_union = unary_union(crimea_region.geometry)

    # 加载CPIS数据
    cpis = gpd.read_file(cpis_shp)
    num_features = len(cpis)
    # 加载NDVI和原始影像
    bands = rasterio.open(four_band_raster)  # 'EPSG:3857'
    # 初始化输出数据
    results = []
    # 遍历CPIS点
    allActiveNum_K = 0
    allActiveNum_C = 0
    allinActiveNum_K = 0
    allinActiveNum_C = 0
    for idx, row in tqdm(cpis.iterrows(), total=num_features, desc="Processing CPIS..."):
        # --- 添加检查 ---
        if row['geometry'] is None:
            print(f"Skipping row {idx} due to missing geometry.")
            continue
        # --- 检查结束 ---
        cpis_id = idx
        radius = row['radius']
        area = row['area']
        if radius<10 or area <10:
            break
        # 获取最大内接正方形
        inner_square = get_max_inscribed_square(row['geometry'])
        # 判断是否活跃
        active = False
        # 计算4波段均值
        blue_mean, green_mean, red_mean, nir_mean = calculate_raster_mean(bands, inner_square)
        # 计算自带波段低NDVI值
        ndvig_mean = (nir_mean - red_mean) / (nir_mean + red_mean)
        if ndvig_mean is not None and ndvig_mean > ndvi_threshold:
            # 计算亮度,深绿色亮度值低
            sum_all = blue_mean + green_mean + red_mean
            grey_mean = 0.33 * sum_all  # 亮度计算：RGB均值
            # 计算绿色主导性
            green_dominance = green_mean / sum_all
            # 判断活跃状态
            # 2011 650 0.4 1.2 1.2
            # 2012 650 0.4 1.2 1.2
            if grey_mean < grey_threshold and green_dominance > green_dominance_threshold and green_mean > scale * red_mean and green_mean > scale * blue_mean:
                active = True
        # 判断CPIS所属区域
        region_name = None
        herson_inner_square = reproject_geometry(inner_square, cpis.crs, herson_region.crs)
        crimea_inner_square = reproject_geometry(inner_square, cpis.crs, crimea_region.crs)

        if herson_inner_square.intersects(herson_union):
            region_name = 1  # 赫尔松
            if active == True:
                allActiveNum_K = allActiveNum_K + 1
            else:
                allinActiveNum_K = allinActiveNum_K + 1
        elif crimea_inner_square.intersects(crimea_union):
            region_name = 2  # 克里米亚
            if active == True:
                allActiveNum_C = allActiveNum_C + 1
            else:
                allinActiveNum_C = allinActiveNum_C + 1
        else:
            region_name = 0  # 不在范围内
        # 记录结果
        results.append({
            'ID': cpis_id,
            'radius': radius,
            'area': area,
            'active': active,
            'region': region_name,
            'geometry': row['geometry']  # 保留几何信息
        })

    # 转换为GeoDataFrame
    result_gdf = gpd.GeoDataFrame(results, crs=cpis.crs)
    # 保存为新的矢量文件
    result_gdf.to_file(output_shp_path, driver="ESRI Shapefile")
    print("两区域总数量：", allActiveNum_K + allActiveNum_C+allinActiveNum_C+allinActiveNum_K,"  ", allActiveNum_K + allActiveNum_C, "  ", allinActiveNum_C+allinActiveNum_K)
    print("克里米亚总量：",allActiveNum_C + allinActiveNum_C, "  ", allActiveNum_C, "  ", allinActiveNum_C)
    print("赫尔松总数量：",allActiveNum_K + allinActiveNum_K, "  ", allActiveNum_K, "  ", allinActiveNum_K)


# 示例调用
output_shp_path_dir = output_commom_path_dir
output_shp_path = output_shp_path_dir + output_shp_name
process_cpis_activity(herson_shp_path, crimea_shp_path, cpis_shp_path, four_band_raster_path, output_shp_path)