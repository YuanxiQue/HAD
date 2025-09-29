
""" If the ADNI dataset is not available, set RAMDON_DATASETS_TEST to True to fill with random data. """

RAMDON_DATASETS_TEST = True  # (default: True) If False, the ADNI dataset will be used. If True, random data will be generated.

if RAMDON_DATASETS_TEST:

    IMG_PATH, TABLE_PATH = None, None

else:
    
    """ Please set the paths to the ADNI dataset in your local environment, if you have it. """

    IMG_PATH = '/path/to/IMG_of_MRI_and_PET_FOLDER(.pth)/' # Path to the folder containing the images (MRI, PET); tensor[D, D, D]
    TABLE_PATH = 'tables/filtered_ADNI.xlsx'  # Path to the table containing the ADNI data (BIO, CAD). (The format should comply with the proposed table framework)