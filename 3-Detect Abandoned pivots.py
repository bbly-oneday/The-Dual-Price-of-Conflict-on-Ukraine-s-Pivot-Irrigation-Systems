# -*- coding: utf-8 -*-
"""
Final Version
时空变化检测脚本（V3 - 增加按区域分解统计）：
用于比较两个时间点的地理要素，分类为“保持不变”、“新增”、“丢失”，
并分别统计每个子区域内的变化数量。

Example：Using 2013 as the reference year and 2018 as the comparison year

"""

import geopandas as gpd
import matplotlib.pyplot as plt
from rtree import index
from shapely.ops import unary_union
import warnings
import pandas as pd

# --- 1. 参数与环境配置 ---

warnings.filterwarnings('ignore', 'GeoSeries.notna', UserWarning)


class AnalysisParameters:
    """统一管理所有分析参数"""
    PATH = "/5-annual active and inactive pivots-shapefile-result/"

    # 【修改】使用字典来定义研究区，以便保留名称用于统计
    REGIONAL_AREAS = {
        'Crimea': PATH + "Crimea.shp",
        'Kherson': PATH + "Kherson.shp"
    }

    SHAPEFILE_2013_PATH = PATH + "2013.shp"
    SHAPEFILE_2018_PATH = PATH + "2028.shp"
    OUTPUT_PREFIX = "2013-18-pivot_change_analysis_result"

    DISTANCE_THRESHOLD = 500
    AREA_CHANGE_THRESHOLD = 0.5

    PLOT_DPI = 330
    PLOT_FORMAT = 'tiff'

    COLOR_UNCHANGED = '#4FAD5B'
    COLOR_ADDED = '#2F6EBA'
    COLOR_abandoned = '#D54E26'
    COLOR_AOI = '#EEEEEE'


# --- 2. 数据加载与预处理模块 ---

def load_and_clean_gdf(file_path):
    try:
        gdf = gpd.read_file(file_path)
        gdf.geometry = gdf.geometry.buffer(0)
        gdf = gdf[~gdf.geometry.is_empty].copy().reset_index(drop=True)
        print(f"✔ 成功读取并清理: {file_path} | 要素数: {len(gdf)}")
        return gdf
    except Exception as e:
        print(f"✘ 读取文件失败: {file_path} | 错误: {e}")
        return None


def prepare_area_of_interest(regional_areas_info):
    """
    【已更新】
    加载、合并研究区，并同时返回合并后的总范围和带名称的独立分区。
    【已修正】在合并前强制统一所有分区的坐标系。
    返回:
        aoi_gdf (GeoDataFrame): 合并后的总分析范围。
        named_regions_gdf (GeoDataFrame): 包含独立区域及其名称的GeoDataFrame。
    """
    gdfs = []
    base_crs = None  # 初始化基准坐标系

    # 按顺序加载并统一坐标系
    for i, (name, path) in enumerate(regional_areas_info.items()):
        gdf = load_and_clean_gdf(path)
        if gdf is None:
            raise ValueError(f"区域文件 '{name}' 加载失败。")

        # 关键修复：
        # 将第一个文件的CRS作为基准，并将后续所有文件转换为该CRS
        if i == 0:
            base_crs = gdf.crs
            print(f"  - 基准坐标系已设置为: {base_crs.name}")
        else:
            if gdf.crs != base_crs:
                print(f"  - 正在将 '{name}' 的坐标系从 '{gdf.crs.name}' 转换为 '{base_crs.name}'...")
                gdf = gdf.to_crs(base_crs)

        gdf['region_name'] = name
        gdfs.append(gdf)

    # 由于列表中的所有GeoDataFrame都已是相同CRS，现在可以安全地合并
    named_regions_gdf = pd.concat(gdfs, ignore_index=True)

    # 创建合并后的总分析范围
    merged_geom = unary_union(named_regions_gdf.geometry)
    aoi_gdf = gpd.GeoDataFrame(geometry=[merged_geom], crs=base_crs)

    print(f"✔ 研究区域准备就绪，总面积: {aoi_gdf.geometry.area.sum() / 1e6:.2f} 平方公里。")
    return aoi_gdf, named_regions_gdf


def filter_and_prepare_features(feature_path, aoi_gdf):
    features_gdf = load_and_clean_gdf(feature_path)
    if features_gdf is None: return None
    features_gdf = features_gdf.to_crs(aoi_gdf.crs)
    original_count = len(features_gdf)
    aoi_geom = aoi_gdf.geometry.iloc[0]
    mask = features_gdf.geometry.intersects(aoi_geom)
    filtered_gdf = features_gdf[mask].copy().reset_index(drop=True)
    filtered_gdf['area'] = filtered_gdf.geometry.area
    filtered_gdf['centroid'] = filtered_gdf.geometry.centroid
    print(f"✔ 要素筛选完成: {feature_path} | 原始: {original_count} -> 筛选后: {len(filtered_gdf)}")
    return filtered_gdf


# --- 3. 核心匹配逻辑模块 (无变动) ---

def find_best_match_in_one_direction(source_gdf, target_gdf, params):
    target_idx = index.Index()
    for i, geom in enumerate(target_gdf.geometry):
        target_idx.insert(i, geom.bounds)
    matches = {}
    for s_idx, source_row in source_gdf.iterrows():
        source_centroid = source_row['centroid']
        source_area = source_row['area']
        search_bounds = source_centroid.buffer(params.DISTANCE_THRESHOLD * 1.1).bounds
        potential_matches = []
        for t_idx in target_idx.intersection(search_bounds):
            target_row = target_gdf.iloc[t_idx]
            distance = source_centroid.distance(target_row['centroid'])
            if distance < params.DISTANCE_THRESHOLD:
                target_area = target_row['area']
                if max(source_area, target_area) > 0:
                    area_change = abs(source_area - target_area) / max(source_area, target_area)
                    if area_change < params.AREA_CHANGE_THRESHOLD:
                        potential_matches.append({'distance': distance, 'target_index': t_idx})
        if potential_matches:
            best_match = min(potential_matches, key=lambda x: x['distance'])
            matches[s_idx] = best_match['target_index']
    return matches


def perform_bidirectional_matching(gdf_2013, gdf_2018, params):
    print("\n--- 开始双向匹配过程 ---")
    print("  - 正在进行正向匹配 (2018 -> 2013)...")
    matches_2018_to_2013 = find_best_match_in_one_direction(gdf_2018, gdf_2013, params)
    print("  - 正在进行反向匹配 (2013 -> 2018)...")
    matches_2013_to_2018 = find_best_match_in_one_direction(gdf_2013, gdf_2018, params)
    final_matched_pairs = []
    for idx_2013, matched_idx_2018 in matches_2013_to_2018.items():
        if matches_2018_to_2013.get(matched_idx_2018) == idx_2013:
            final_matched_pairs.append((idx_2013, matched_idx_2018))
    print(f"✔ 双向匹配完成，确认了 {len(final_matched_pairs)} 对“保持不变”的要素。")
    return final_matched_pairs


# --- 4. 分类与统计模块 ---

def classify_changes(gdf_2013, gdf_2018, matched_pairs):
    print("\n--- 开始进行变化分类 ---")
    matched_indices_2013 = {p[0] for p in matched_pairs}
    matched_indices_2018 = {p[1] for p in matched_pairs}
    unchanged = gdf_2018.iloc[list(matched_indices_2018)].copy()
    unchanged['category'] = 'Unchanged'
    added_indices = set(gdf_2018.index) - matched_indices_2018
    added_candidates = gdf_2018.iloc[list(added_indices)].copy()
    abandoned_indices = set(gdf_2013.index) - matched_indices_2013
    abandoned_candidates = gdf_2013.iloc[list(abandoned_indices)].copy()
    unchanged_geoms_2013 = gdf_2013.iloc[list(matched_indices_2013)].copy()
    if not unchanged.empty:
        unchanged_union_2018 = unary_union(unchanged.geometry)
        unchanged_union_2013 = unary_union(unchanged_geoms_2013.geometry)
        add_mask = ~added_candidates.geometry.intersects(unchanged_union_2018)
        added = added_candidates[add_mask].copy()
        abandoned_mask = ~abandoned_candidates.geometry.intersects(unchanged_union_2013)
        abandoned = abandoned_candidates[abandoned_mask].copy()
    else:
        added = added_candidates
        abandoned = abandoned_candidates
    added['category'] = 'Added'
    abandoned['category'] = 'abandoned'
    print("✔ 要素分类完成，已确保类别间严格互斥。")
    return unchanged, added, abandoned


# 【新增】按区域统计的函数
def calculate_and_print_regional_stats(unchanged, added, abandoned, named_regions_gdf):
    """
    使用空间连接计算每个独立区域内各类变化要素的数量，并打印统计表。
    """
    print("\n====== 区域分解统计 (Regional Breakdown) ======")

    # 内部辅助函数，对输入的GDF进行区域统计
    def get_regional_counts(features_gdf):
        if features_gdf.empty:
            return pd.Series(dtype=int)  # 如果为空，返回一个空的Series
        # 空间连接：将每个要素与其所在的区域（Crimea/Kherson）关联起来
        # predicate='intersects' 确保即使要素跨界也能被统计
        joined = gpd.sjoin(features_gdf, named_regions_gdf, how='inner', predicate='intersects')
        # 按区域名称统计要素数量
        return joined['region_name'].value_counts()

    # 对三类变化分别进行统计
    stats = {
        '保持不变 (Unchanged)': get_regional_counts(unchanged),
        '新增 (Added)': get_regional_counts(added),
        '丢失 (abandoned)': get_regional_counts(abandoned)
    }

    # 将统计结果整理成一个美观的DataFrame表格
    result_df = pd.DataFrame(stats).fillna(0).astype(int)

    # 计算每行的总计并添加到表格
    result_df['总计 (Total)'] = result_df.sum(axis=1)

    print(result_df)
    print("============================================")


# --- 5. 结果输出模块 ---

def visualize_results(unchanged, added, abandoned, aoi_gdf, params):
    # (此函数无变动)
    print("\n--- 正在生成可视化地图 ---")
    fig, ax = plt.subplots(1, 1, figsize=(12, 12))
    aoi_gdf.plot(ax=ax, color=params.COLOR_AOI, edgecolor='black', linewidth=0.7)
    if not abandoned.empty: abandoned.plot(ax=ax, color=params.COLOR_abandoned, label=f'丢失 (abandoned): {len(abandoned)}')
    if not added.empty: added.plot(ax=ax, color=params.COLOR_ADDED, label=f'新增 (Added): {len(added)}')
    if not unchanged.empty: unchanged.plot(ax=ax, color=params.COLOR_UNCHANGED,
                                           label=f'保持不变 (Unchanged): {len(unchanged)}')
    ax.set_title("2013-2018年 Pivot 要素时空变化分析", fontsize=16, weight='bold')
    ax.set_axis_off()
    plt.legend(loc='lower right', frameon=True, fontsize=10)
    plt.tight_layout()
    output_path = f"{params.OUTPUT_PREFIX}_map.{params.PLOT_FORMAT}"
    plt.savefig(output_path, dpi=params.PLOT_DPI, bbox_inches='tight')
    print(f"✔ 可视化地图已保存至: {output_path}")
    plt.show()


def save_results_to_shapefiles(unchanged, added, abandoned, params):
    # (此函数无变动, 使用上次修正后的版本)
    print("\n--- 正在保存结果至 Shapefiles ---")

    def save_single_gdf(gdf, category_name):
        if not gdf.empty:
            gdf_to_save = gdf.copy()
            if 'centroid' in gdf_to_save.columns:
                gdf_to_save = gdf_to_save.drop(columns=['centroid'])
            try:
                output_path = f"{params.OUTPUT_PREFIX}_{category_name}.shp"
                gdf_to_save.to_file(output_path, driver='ESRI Shapefile', encoding='utf-8')
                print(f"  - 已保存: {output_path}")
            except Exception as e:
                print(f"✘ 保存 {category_name} 文件时发生错误: {e}")

    save_single_gdf(unchanged, "unchanged")
    save_single_gdf(added, "added")
    save_single_gdf(abandoned, "abandoned")
    print("✔ 结果文件保存流程完成。")


# --- 6. 主流程控制 ---

def main():
    """
    主函数，编排整个分析流程。
    """
    print("====== 开始时空变化检测分析 (V3) ======")
    params = AnalysisParameters()

    # 1. 准备数据，【已更新】现在会同时获取总范围和独立分区
    aoi_gdf, named_regions_gdf = prepare_area_of_interest(params.REGIONAL_AREAS)

    gdf_2013 = filter_and_prepare_features(params.SHAPEFILE_2013_PATH, aoi_gdf)
    gdf_2018 = filter_and_prepare_features(params.SHAPEFILE_2018_PATH, aoi_gdf)

    if gdf_2013 is None or gdf_2018 is None:
        print("因数据加载失败，程序终止。")
        return

    # 2. 核心分析 (无变动)
    matched_pairs = perform_bidirectional_matching(gdf_2013, gdf_2018, params)
    unchanged, added, abandoned = classify_changes(gdf_2013, gdf_2018, matched_pairs)

    # 3. 统计与输出
    print(f"unchanged pivots: {len(unchanged)} 个")
    print(f"added pivots    : {len(added)} 个")
    print(f"abandoned pivots    : {len(abandoned)} 个")
    print("==================================")

    # 【新增】调用新的函数进行按区域统计
    calculate_and_print_regional_stats(unchanged, added, abandoned, named_regions_gdf)

    # 4. 生成交付成果 (无变动)
    visualize_results(unchanged, added, abandoned, aoi_gdf, params)
    save_results_to_shapefiles(unchanged, added, abandoned, params)

    print("\n====== Well done ======")


if __name__ == "__main__":
    main()