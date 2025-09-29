

import os 
import pandas as pd

def DX2label( mode:str,DX:str):
    if mode =='ADCN':
        labels_idx = {"CN":0,"AD":1}
    elif mode =='MCICN':
        labels_idx = {"CN":0,"MCI":1}
    elif mode =='ADMCI':
        labels_idx = {"MCI":0,"AD":1}
    else:
        raise ValueError("error mode")
    if DX in labels_idx.keys():
        return labels_idx[DX]
    else:
        return None
def find_image_pth_path(sub:str,mon:str):
    mon = 'm0' if mon=='bl' else mon
    mri_path = sub+mon+'_MRI.pth'
    pet_path = sub+mon+'_PET.pth'
    return (mri_path,pet_path)

class Excel_data_reader():

    def __init__(self, excel_path:str,mode):
        self.mode = mode
        self.df = pd.read_excel(excel_path)
        self.scale_name = ['CDRSB','ADAS11','ADAS13','ADASQ4','MMSE','RAVLT_immediate',
                      'RAVLT_learning','RAVLT_forgetting','RAVLT_perc_forgetting',
                      'LDELTOTAL','TRABSCOR','FAQ','MOCA','EcogPtMem','EcogPtLang',
                      'EcogPtVisspat','EcogPtPlan','EcogPtOrgan','EcogPtDivatt',
                      'EcogPtTotal','EcogSPMem','EcogSPLang','EcogSPVisspat',
                      'EcogSPPlan','EcogSPOrgan','EcogSPDivatt','EcogSPTotal',
                      'mPACCdigit','mPACCtrailsB']
        self.scale_val = []
        self.mri_path,self.pet_path = [],[]
        self.biomarker = []
        self.labels = []
        self.read_biomarks()
        
    def read_biomarks(self):
        convert = lambda x: float(x.replace('>', '').replace('<',''))
        count =0
        for index, row in self.df.iterrows():
            
            scale_val_row = []
            biomarker_row = []
            if not row.empty and pd.notna(row['RID']) and pd.notna(row['DX']):
                if DX2label(self.mode,row['DX']) is None:
                    continue
                else:
                    self.labels.append(DX2label(self.mode,row['DX']))
                count+=1
                Subid = row['PTID']
                Month = row['VISCODE2']

                (mri_path_row,pet_path_row) = find_image_pth_path(Subid,Month)
                abeta = convert(str(row['ABETA'])) if pd.notna(row['ABETA']) else None
                tau = convert(str(row['TAU'])) if pd.notna(row['TAU']) else None
                ptau = convert(str(row['PTAU'])) if pd.notna(row['PTAU']) else None
                biomarker_row = [abeta,tau,ptau]

                for name in self.scale_name:
                    if pd.notna(row[name]):
                        scale_val_row.append(row[name])
                    else:
                        scale_val_row.append(None)
                self.biomarker.append(biomarker_row)
                self.scale_val.append(scale_val_row)

                self.mri_path.append(mri_path_row)
                self.pet_path.append(pet_path_row)
        print()
        print('Dataset size：', count)
        print()
    def getInfo(self):
        return  self.labels,self.mri_path,self.pet_path,self.biomarker,self.scale_val
        
def main():
    base_folder = '/data/queyuanxi/Datasets/data_pth76'
    excel_path = '/mnt/e/ADNI_data/filtered_ADNIMERGE_5class.xlsx'

    reader=Excel_data_reader(excel_path,'ADCN')
    (labels,mri_path,pet_path,biomarker,scale_val,inc_bit_ind) = reader.getInfo()
    pass

if __name__ == '__main__':
    main()