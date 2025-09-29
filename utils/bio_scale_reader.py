

import os 
import pandas as pd

def getIDandMonth(sub:str):
    li = os.path.basename(sub).split('_')[:2]#'sub-ADNI002S1268' and 'ses-M048'
    Id_, Month_ = li[0],li[1]
    ID_s = Id_.split('ADNI')[1].split('S')
    Id = ID_s[0]+'_S_'+ID_s[1]
    Month_ = Month_.split('M')[-1] #048
    if Month_ == '000':
        Month = 'bl'
    else:
        Month = 'm'+ str(int(Month_))
    return Id, Month




class Excel_data_reader():
    def __init__(self, df:pd):
        self.df = df

    def read_biomarks(self,subid_path:str):
        
        sub = subid_path
        ID, Month = getIDandMonth(sub)
        row = self.df[(self.df['PTID'] == ID) & (self.df['VISCODE2'] == Month)]
        convert = lambda x: float(x.replace('>', '').replace('<',''))
        if not row.empty:
            abeta = convert(str(row['ABETA'].values[0])) if pd.notna(row['ABETA'].values[0]) else None
            tau = convert(str(row['TAU'].values[0])) if pd.notna(row['TAU'].values[0]) else None
            ptau = convert(str(row['PTAU'].values[0])) if pd.notna(row['PTAU'].values[0]) else None

            return [abeta, tau, ptau]
        else:
            return [None, None, None]
        
    def read_clinical_scale(self,subid_path:str):
        sub = subid_path
        ID, Month = getIDandMonth(sub)
        row = self.df[(self.df['PTID'] == ID) & (self.df['VISCODE2'] == Month)]
        scale_name = ['CDRSB','ADAS11','ADAS13','ADASQ4','MMSE','RAVLT_immediate',
                      'RAVLT_learning','RAVLT_forgetting','RAVLT_perc_forgetting',
                      'LDELTOTAL','TRABSCOR','FAQ','MOCA','EcogPtMem','EcogPtLang',
                      'EcogPtVisspat','EcogPtPlan','EcogPtOrgan','EcogPtDivatt',
                      'EcogPtTotal','EcogSPMem','EcogSPLang','EcogSPVisspat',
                      'EcogSPPlan','EcogSPOrgan','EcogSPDivatt','EcogSPTotal',
                      'mPACCdigit','mPACCtrailsB']
        values = [] 
        inc_bit_ind = [] 
        if not row.empty:
            for name in scale_name:
                if pd.notna(row[name].values[0]):
                    values.append(row[name].values[0])
                    inc_bit_ind.append(1.0)
                else:
                    values.append(None)
                    inc_bit_ind.append(0.)
            return values, inc_bit_ind
        else:
            return [None]*29, [None]*29
        

if __name__ == '__main__':
    base_folder = '/mnt/e/ADNI_data/T1-ABETA'
    excel_path = 'filtered_ADNI.xlsx'
    df = pd.read_excel(excel_path)
    reader=Excel_data_reader(df)
    print(reader.read_clinical_scale('/mnt/e/ADNI_data/T1-ABETA/sub-ADNI014S2185/ses-M000/t1/sub-ADNI014S2185_ses-M000_space-Ixi549Space_T1w_brain.nii.gz'))
