
import h5py
import numpy as np
from collections import defaultdict

def load_h5_to_dict(file_path):
    """将HDF5文件内容加载到字典中（持久化保存数据）"""
    data_dict = {}
    with h5py.File(file_path, 'r') as f:
        # 递归提取所有数据集
        def _extract(name, obj):
            if isinstance(obj, h5py.Dataset):
                data_dict[name] = np.array(obj)  # 转换为numpy数组存入内存
        f.visititems(_extract)
    return data_dict

def merge_data_dict(data):
    # 先按类别分组，整理数据
    category_dict = defaultdict(dict)
    for key in data.keys():
        category, field = key.split('/')  # 拆分出类别（如class_0）和字段（如duty_cycle）
        category_dict[category][field] = data[key]
    # 准备合并后的结果字典
    merged_result = defaultdict(list)
    # 获取所有字段（假设各类别字段一致，可从任意一个类别取字段列表，这里选class_0）
    fields = next(iter(category_dict.values())).keys()
    for field in fields:
        arr_list = []
        for category in category_dict:
            arr_list.append(category_dict[category][field])
        merged_result[field] = np.concatenate(arr_list, axis=0)
    return merged_result

if __name__ == '__main__':

    file_path = r"D:\th_workspace\proj2025\new_student_proj\balanced_dataset.h5"
    data = load_h5_to_dict(file_path)  # 现在得到的是包含所有数据的字典

    for key, value in data.items():
        if isinstance(value, np.ndarray):
            print(f"{key}: 形状={value.shape}, 数据类型={value.dtype}")
        elif isinstance(value, (list, dict)):
            print(f"{key}: 类型={type(value)}, 长度={len(value)}")