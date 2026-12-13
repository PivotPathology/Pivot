import os

dataset_dir = os.environ.get("PIVOT_DATA_ROOT")
dataset_configs = {
    # 'wsss4luad': {
    #     'img_key': 'image_path',
    #     # 'caption_key': 'text_style_4',
    #     'caption_key': 'caption',
    #     'sep': ',',
    #     'csv_path': 'zero_shot_standard_csvs/wsss4luad.conch.csv'
    # },
    'bach': {
        'img_key': 'filepath',
        'caption_key': 'caption',
        'sep': ',',
        'csv_path': 'zero_shot_standard_csvs/bach.csv'
    },
    'pannuke': {
        'img_key': 'image',
        'caption_key': 'text_style_4',
        'sep': ',',
        'csv_path': 'zero_shot_standard_csvs/pannuke.csv'
    },
    'LC25000': {
        'img_key': 'filepath',
        'caption_key': 'caption',
        'sep': ',',
        'csv_path': 'zero_shot_standard_csvs/LC25000.csv'
    },
    # 'SICAP': {
    #     'img_key': 'filepath',
    #     'caption_key': 'caption',
    #     'sep': ',',
    #     # 'csv_path': 'zero_shot_standard_csvs/SICAP.csv'
    #     'csv_path': 'zero_shot_standard_csvs/sicap_test_split.csv'
    # },
    'SkinCancer': {
        'img_key': 'filepath',
        'caption_key': 'caption',
        'sep': ',',
        'csv_path': 'zero_shot_standard_csvs/SkinCancer.csv'
    },
    # 'CRC-100K': {
    #     'img_key': 'image_path',
    #     'caption_key': 'label',
    #     'sep': ',',
    #     'csv_path': 'zero_shot_standard_csvs/CRC-100K.csv'
    # },
    'CRC-MSI': {
        'img_key': 'image_path',
        'caption_key': 'label',
        'sep': ',',
        'csv_path': 'zero_shot_standard_csvs/CRC-MSI.csv'
    },
    'RenalCell': {
        'img_key': 'image_name',
        'caption_key': 'caption',
        'sep': ',',
        'csv_path': 'zero_shot_standard_csvs/RenalCell.csv'
    }
}
