#!/usr/bin/env python
# coding: utf-8

# Housing project coding

# In[ ]:





# 
# Import library 

# In[1]:


#!pip install --upgrade numpy pandas scipy
#!pip install --upgrade openpyxl
#!pip install xlrd  # Required for reading Excel files

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.iolib.summary2 import summary_col
from scipy import stats

print("✅ Libraries imported successfully")


# Import, clean, and merge data

# In[2]:


# read original data downloaded from psid
df = pd.read_csv('J333247.csv')
df
df.isna().sum()
df.shape


# In[3]:


# LOAD AND PROCESS J357132.xlsx - Extract household head indicators

import zipfile
import xml.etree.ElementTree as ET

file_path = 'J357132.xlsx'

try:
    with zipfile.ZipFile(file_path, 'r') as zip_ref:
        # Read shared strings for proper cell values
        try:
            shared_strings_data = zip_ref.read('xl/sharedStrings.xml')
            shared_root = ET.fromstring(shared_strings_data)
            shared_strings = []
            for si in shared_root.findall('{http://schemas.openxmlformats.org/spreadsheetml/2006/main}si'):
                t = si.find('{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t')
                if t is not None:
                    shared_strings.append(t.text)
        except:
            shared_strings = []
        
        # Read the main sheet data
        sheet_data = zip_ref.read('xl/worksheets/sheet1.xml')
    
    # Parse the XML
    root = ET.fromstring(sheet_data)
    ns = {'main': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    
    rows = root.findall('.//main:row', ns)
    
    data = []
    for row in rows:
        row_data = []
        for cell in row.findall('main:c', ns):
            cell_type = cell.get('t', 'n')
            value_elem = cell.find('main:v', ns)
            
            if value_elem is not None:
                value = value_elem.text
                if cell_type == 's':
                    try:
                        value = shared_strings[int(value)]
                    except:
                        pass
                row_data.append(value)
            else:
                row_data.append(None)
        
        if any(row_data):
            data.append(row_data)
    
    # First row is headers
    headers = data[0]
    df_j357132 = pd.DataFrame(data[1:], columns=headers)
    
    print(f"✅ J357132.xlsx loaded: {df_j357132.shape}")
    print(f"   Columns: {list(df_j357132.columns)[:10]}...")
    
except Exception as e:
    print(f"Error loading J357132.xlsx: {e}")
    import traceback
    traceback.print_exc()


# In[4]:


# CREATE ID IN J357132 AND MAIN DATA, THEN MERGE

# Create ID in J357132
df_j357132['ER30001'] = pd.to_numeric(df_j357132['ER30001'], errors='coerce')
df_j357132['ER30002'] = pd.to_numeric(df_j357132['ER30002'], errors='coerce')
df_j357132['id'] = (df_j357132['ER30001'] * 1000 + df_j357132['ER30002']).astype('Int64')

print(f"\n✅ J357132 ID created: {df_j357132['id'].notna().sum()} valid IDs")

# Create ID in main data
df['ER30001'] = pd.to_numeric(df['ER30001'], errors='coerce')
df['ER30002'] = pd.to_numeric(df['ER30002'], errors='coerce')
df['id'] = (df['ER30001'] * 1000 + df['ER30002']).astype('Int64')

print(f"✅ Main data ID created: {df['id'].notna().sum()} valid IDs")

# Merge J357132 with main data
print(f"\nMerging data...")
print(f"  Main data shape: {df.shape}")
print(f"  J357132 data shape: {df_j357132.shape}")

df = df.merge(df_j357132[['id', 'ER34103', 'ER34203', 'ER34303', 'ER34503', 'ER34703', 'ER34903']], 
              on='id', how='left', suffixes=('', '_enrichment'))

print(f"  Merged data shape: {df.shape}")
print(f"\n✅ Merge complete!")


# In[5]:


# CONVERT HOUSEHOLD HEAD VARIABLES TO NUMERIC AND FILTER

# Convert relation-to-head variables to numeric
rel_vars = ['ER34103', 'ER34203', 'ER34303', 'ER34503', 'ER34703', 'ER34903']
for var in rel_vars:
    if var in df.columns:
        df[var] = pd.to_numeric(df[var], errors='coerce')

# Create household head flag (value = 10 indicates household head)
df['is_household_head'] = (
    (df['ER34103'] == 10) | 
    (df['ER34203'] == 10) | 
    (df['ER34303'] == 10) | 
    (df['ER34503'] == 10) | 
    (df['ER34703'] == 10) | 
    (df['ER34903'] == 10)
)

print(f"\n📊 HOUSEHOLD HEAD DISTRIBUTION:")
print(f"  Total records: {len(df):,}")
print(f"  Household heads: {df['is_household_head'].sum():,}")
print(f"  Non-heads/missing: {(~df['is_household_head']).sum():,}")

# Filter to household heads only
df = df[df['is_household_head'] == True].copy()

print(f"\n✅ FILTERED TO HOUSEHOLD HEADS ONLY")
print(f"   New data shape: {df.shape}")
print(f"   Unique families: {df['ER30001'].nunique():,}")


# In[6]:


# clean and recode data for the each wave

# 2011
df['year2011'] = 2011

#df['grad2011'] =df['ER51926']
#df['grad2011'] = df['grad2011'].replace({value: 0 if 1901 <= value <= 2009 else value for value in df['grad2011']})

# Further replacement for specific values
#df['grad2011'] = df['grad2011'].replace({2010:1,2011: 1,9996: 0,9998: np.nan,9999: np.nan,0: np.nan})
df['slwhether2011'] = df['ER48941'].replace({1: 1, 5: 0, 8: np.nan, 9: np.nan})

#df['loanamt2011']=df['ER48945'].replace({1:9999997: 1, 0:0,  9999998:np.nan, 9999999:np.nan})
df['age2011'] = df['ER47317'].replace(999, np.nan)
df['sex2011'] = df['ER47318'].replace({1: 0, 2: 1})
#df.rename(columns={'ER47320': 'nchild2011'}, inplace=True)

# df.rename(columns={'ER52405': 'wcdegree2011'}, inplace=True)
df['owner2011'] = df['ER47329'].replace({1: 1, 5: 0, 8: np.nan})
df['parentfstatus2011']=df['ER51901'].replace({1: 0, 3:0,5:1,8:np.nan,9:np.nan})

#df['parentfstatus2011']=df['ER51901'].replace({1: 0, 3:1,5:1,8:np.nan,9:np.nan})
df['black2011'] = df['ER51904'].replace({1: 0, 2: 1, 3: np.nan, 4: np.nan, 5:np.nan, 7: np.nan, 8: np.nan, 9: np.nan})
df['mar2011'] = df['ER52407'].replace({1:1,2:0,3:0,4:0,5:0,9:np.nan})
df['state2011'] = df['ER47303'].replace({90:np.nan, 0:np.nan})

#df['wcdegree2011'] = df['ER51928'].replace({9: np.nan, 8: np.nan, 0: np.nan, 5: 0})
df['fincome2011'] = df['ER52343']
df.loc[df['fincome2011'] < 1, 'fincome2011'] = np.nan
df.loc[df['fincome2011'] > 1000000, 'fincome2011'] = np.nan
df['fincome2011'] = np.log(df['fincome2011'])

# student loan amount
df.rename(columns={'ER48945': 'slamount2011'}, inplace=True)

# Apply transformations to the 'slamount2011' column
def transform_value(x):
   if x > 9999997:
       return np.nan
   elif x == 0:
       return 0
   else:
       return np.log(x)

df['slamount2011'] = df['slamount2011'].apply(transform_value)

# employment status
df.rename(columns={'ER47448': 'employ2011'}, inplace=True)
# Recode values in the 'employ2011' column
df['employ2011'] = df['employ2011'].apply(lambda x: 1 if x == 1 else (np.nan if x == 99 else 0))


# In[7]:


# FILTER TO HOUSEHOLD HEADS AGED 20-30 IN 2011

# Use age2011 variable for the age filter
# age2011 was created from ER47317 (age in 2011)

print(f"\n📊 AGE FILTERING:")
print(f"  Data before age filter: {len(df):,} records")
print(f"  Age2011 range: {df['age2011'].min():.0f} - {df['age2011'].max():.0f}")

# Filter to ages 20-30 in 2011
df = df[(df['age2011'] >= 20) & (df['age2011'] <= 30)].copy()

print(f"\n✅ FILTERED TO AGES 20-30 IN 2011")
print(f"   New data shape: {df.shape}")
print(f"   Unique families: {df['ER30001'].nunique():,}")
print(f"   Mean age: {df['age2011'].mean():.1f}")
print(f"   Age range: {df['age2011'].min():.0f} - {df['age2011'].max():.0f}")


# In[8]:


# Define conditions of educational variable 
conditions = [
    df['ER51926'].between(1901, 2011),  # Values between 1901 and 2011
    df['ER51926'] == 9996,              # Value is 9996
    df['ER51926'].isin([9998, 9999, 0])    # Value is 9998 or 9999
]

# Define corresponding choices
choices = [
    3,  # College Graduate
    2,  # Still in College
    1   # Did Not Attend College, Drop Out, etc.
]

# Create a new column 'grad2011' with coded values
df['grad2011'] = np.select(conditions, choices, default=0)  # default=0 if none of the conditions are met


# In[9]:


#2013
df['year2013'] = 2013
#df['grad2013'] =df['ER57682']
#df['grad2013'] = df['grad2013'].replace({value: 0 if 1901 <= value <= 2011 else value for value in df['grad2013']})

# Further replacement for specific values
#df['grad2013'] = df['grad2013'].replace({2012:1,2013: 1,9996: 0,9998: np.nan,9999: np.nan,0: np.nan})
df['age2013'] = df['ER53017'].replace(999, np.nan)
df['sex2013'] = df['ER53018'].map({1: 0, 2: 1})
df['owner2013'] = df['ER53029'].replace({1: 1, 5: 0, 8: np.nan})
df['slwhether2013'] = df['ER54692'].replace({1: 1, 5: 0, 8: np.nan, 9: np.nan})
df['parentfstatus2013']=df['ER57656'].replace({1: 0, 3:0,5:1,8:np.nan,9:np.nan})
#df['parentfstatus2013']=df['ER57656'].replace({1: 0, 3:1,5:1,8:np.nan,9:np.nan})
df['mar2013'] = df['ER58225'].replace({1:1,2:0,3:0,4:0,5:0,9:np.nan})
df['state2013'] = df['ER60003'].replace({99: np.nan, 0: np.nan})
#df['wcdegree2013'] = df['ER57684'].replace({9: np.nan, 0: np.nan, 5: 0})
df = df.rename(columns={'ER58152': 'fincome2013'})
df.loc[df['fincome2013'] < 1, 'fincome2013'] = np.nan
df.loc[df['fincome2013'] > 1000000, 'fincome2013'] = np.nan
df['fincome2013'] = np.log(df['fincome2013'])
#df.rename(columns={'ER53020': 'nchild2013'}, inplace=True)
df['black2013'] = df['ER57659'].replace({1: 0, 2: 1, 3: np.nan, 4: np.nan, 5:np.nan, 7: np.nan, 9: np.nan})
#df['wcdegree2013'] = df['ER57684'].replace({9: np.nan, 0: np.nan, 5: 0})

# student loan amount
df.rename(columns={'ER54697': 'slamount2013'}, inplace=True)

# Apply transformations to the 'slamount2011' column
def transform_value(x):
   if x > 9999997:
       return np.nan
   elif x == 0:
       return 0
   else:
        return np.log(x)

df['slamount2013'] = df['slamount2013'].apply(transform_value)

# employment status
df.rename(columns={'ER53148': 'employ2013'}, inplace=True)
# Recode values in the 'employ2011' column
df['employ2013'] = df['employ2013'].apply(lambda x: 1 if x == 1 else (np.nan if x == 99 else 0))


# In[10]:


# Define conditions of educational variable 
conditions = [
    df['ER57682'].between(1901, 2013),  # Values between 1901 and 2013
    df['ER57682'] == 9996,              # Value is 9996
    df['ER57682'].isin([9998, 9999, 0])    # Value is 9998 or 9999
]

# Define corresponding choices
choices = [
    3,  # College Graduate
    2,  # Still in College
    1   # Did Not Attend College, Drop Out, etc.
]

# Create a new column 'grad2011' with coded values
df['grad2013'] = np.select(conditions, choices, default=0)  # default=0 if none of the conditions are met

# print(df['grad2013'].value_counts(normalize=True) * 100)


# In[11]:


# 2015
df['year2015'] = 2015
df.rename(columns={'ER60017': 'age2015',
'ER60018': 'sex2015',
'ER60021': 'nchild2015',
'ER60030': 'owner2015',
'ER64807': 'parentfstatus2015',                  
'ER64810': 'black2015',
'ER65461': 'mar2015',
'ER65349': 'fincome2015',
'ER61803': 'slwhether2015',
#'ER64834': 'grad2015'
#'ER61808': 'loanamt2015'
}, 
inplace=True)

df['age2015'] = df['age2015'].replace(999, np.nan)
# df['grad2015'] = df['grad2015'].replace({value: 0 if 1920 <= value <= 2013 else value for value in df['grad2015']})

# Further replacement for specific values
# df['grad2015'] = df['grad2015'].replace({2014:1, 2015: 1,9996: 0,9999: np.nan,0: np.nan})
df['sex2015'] = df['sex2015'].map({1: 0, 2: 1})
df['owner2015'] = df['owner2015'].replace({1: 1, 5: 0, 8: np.nan})
df['slwhether2015'] = df['slwhether2015'].replace({1: 1, 5: 0, 8: np.nan, 9: np.nan})
df['parentfstatus2015']=df['parentfstatus2015'].replace({1: 0, 3:0,5:1,8:np.nan,9:np.nan})
#df['parentfstatus2015']=df['parentfstatus2015'].replace({1: 0, 3:1,5:1,8:np.nan,9:np.nan})
df['mar2015'] = df['mar2015'].replace({1:1,2:0,3:0,4:0,5:0,9:np.nan})
df['state2015'] = df['ER66003'].replace({99: np.nan, 0: np.nan})
#df['wcdegree2015'] = df['ER64836'].replace({9: np.nan, 0: np.nan, 5: 0})
#df.rename(columns={'ER60021': 'nchild2015'}, inplace=True)
df.loc[df['fincome2015'] < 1, 'fincome2015'] = np.nan
df.loc[df['fincome2015'] > 1000000, 'fincome2015'] = np.nan
df['fincome2015'] = np.log(df['fincome2015'])
df['black2015'] = df['black2015'].replace({1: 0, 2: 1, 3: np.nan, 4: np.nan, 5:np.nan, 7: np.nan, 9: np.nan})

# student loan amount
df.rename(columns={'ER61808': 'slamount2015'}, inplace=True)

# Apply transformations to the 'slamount2015' column
def transform_value(x):
    if x > 9999997:
        return np.nan
    elif x == 0:
        return 0
    else:
        return np.log(x)

df['slamount2015'] = df['slamount2015'].apply(transform_value)

# employment status
df.rename(columns={'ER60163': 'employ2015'}, inplace=True)
# Recode values in the 'employ2011' column
df['employ2015'] = df['employ2015'].apply(lambda x: 1 if x == 1 else (np.nan if x == 99 else 0))


# In[12]:


# Define conditions of educational variable 
conditions = [
    df['ER64834'].between(1920, 2015),  # Values between 1920 and 2015
    df['ER64834'] == 9996,              # Value is 9996
    df['ER64834'].isin([9998, 9999, 0])    # Value is 9998 or 9999
]

# Define corresponding choices
choices = [
    3,  # College Graduate
    2,  # Still in College
    1   # Did Not Attend College, Drop Out, etc.
]

# Create a new column 'grad2011' with coded values
df['grad2015'] = np.select(conditions, choices, default=0)  # default=0 if none of the conditions are met


# In[13]:


# 2017
df['year2017'] = 2017
df.rename(columns={'ER66017': 'age2017',
'ER66018': 'sex2017',
'ER66030': 'owner2017',
'ER70879': 'parentfstatus2017',                  
'ER70882': 'black2017',
'ER71540': 'mar2017',
'ER71426': 'fincome2017',
'ER67857': 'slwhether2017',
#'ER70906': 'grad2017'
#'ER67862': 'loanamt2017'
}, 
inplace=True)
df['age2017'] = df['age2017'].replace(999, np.nan)
# df['grad2017'] = df['grad2017'].replace({value: 0 if 1920 <= value <= 2015 else value for value in df['grad2017']})
# Further replacement for specific values
# df['grad2017'] = df['grad2017'].replace({2016:1, 2017: 1,9996: 0,9999: np.nan,0: np.nan})
df['sex2017'] = df['sex2017'].map({1: 0, 2: 1})
df['owner2017'] = df['owner2017'].replace({1: 1, 5: 0, 8: np.nan})
df['slwhether2017'] = df['slwhether2017'].replace({1: 1, 5: 0, 8: np.nan, 9: np.nan})
#df['loanamt2017']=df['loanamt2017'].replace({9999998:np.nan, 9999999:np.nan})
df['parentfstatus2017']=df['parentfstatus2017'].replace({1: 0, 3:0,5:1,8:np.nan,9:np.nan})
#df['parentfstatus2017']=df['parentfstatus2017'].replace({1: 0, 3:1,5:1,8:np.nan,9:np.nan})
df['mar2017'] = df['mar2017'].replace({1:1,2:0,3:0,4:0,5:0,9:np.nan})
df['state2017'] = df['ER72003'].replace({99: np.nan, 0: np.nan})
#df['wcdegree2017'] = df['ER70908'].replace({9: np.nan, 0: np.nan, 5: 0})
#df.rename(columns={'ER66021': 'nchild2017'}, inplace=True)
df.loc[df['fincome2017'] < 1, 'fincome2017'] = np.nan
df.loc[df['fincome2017'] > 1000000, 'fincome2017'] = np.nan
df['fincome2017'] = np.log(df['fincome2017'])
df['black2017'] = df['black2017'].replace({1: 0, 2: 1, 3: np.nan, 4: np.nan, 5:np.nan, 7: np.nan, 9: np.nan})

# student loan amount
df.rename(columns={'ER67862': 'slamount2017'}, inplace=True)

# Apply transformations to the 'slamount2017' column
def transform_value(x):
    if x > 9999997:
        return np.nan
    elif x == 0:
        return 0
    else:
        return np.log(x)

df['slamount2017'] = df['slamount2017'].apply(transform_value)

# employment status
df.rename(columns={'ER66164': 'employ2017'}, inplace=True)
# Recode values in the 'employ2011' column
df['employ2017'] = df['employ2017'].apply(lambda x: 1 if x == 1 else (np.nan if x == 99 else 0))


# In[14]:


# Define conditions of educational variable 
conditions = [
    df['ER70906'].between(1920, 2017),  # Values between 1920 and 2017
    df['ER70906'] == 9996,              # Value is 9996
    df['ER70906'].isin([9998, 9999, 0])    # Value is 9998 or 9999
]

# Define corresponding choices
choices = [
    3,  # College Graduate
    2,  # Still in College
    1   # Did Not Attend College, Drop Out, etc.
]

# Create a new column 'grad2011' with coded values
df['grad2017'] = np.select(conditions, choices, default=0)  # default=0 if none of the conditions are met


# In[15]:


# 2019
df['year2019'] = 2019
df.rename(columns={'ER72017': 'age2019',
'ER72018': 'sex2019',
'ER72021': 'nchild2019',
'ER72030': 'owner2019',
'ER76894': 'parentfstatus2019',                  
'ER76897': 'black2019',
'ER77601': 'mar2019',
'ER77599': 'wcdegree2019',
'ER77448': 'fincome2019',
'ER73885': 'slwhether2019',
'ER73890': 'slamount2019',
#'ER76921': 'grad2019'
}, inplace=True)

df['age2019'] = df['age2019'].replace(999, np.nan)
# df['grad2019'] = df['grad2019'].replace({value: 0 if 1920 <= value <= 2017 else value for value in df['grad2019']})

# Further replacement for specific values
# df['grad2019'] = df['grad2019'].replace({2018:1, 2019: 1,9996: 0,9999: np.nan,0: np.nan})
df['sex2019'] = df['sex2019'].map({1: 0, 2: 1})
df['owner2019'] = df['owner2019'].replace({1: 1, 5: 0, 8: np.nan})
df['slwhether2019'] = df['slwhether2019'].replace({1: 1, 5: 0, 8: np.nan, 9: np.nan})
df['parentfstatus2019']=df['parentfstatus2019'].replace({1: 0, 3:0,5:1,8:np.nan,9:np.nan})
df['mar2019'] = df['mar2019'].replace({1:1,2:0,3:0,4:0,5:0,9:np.nan})
df['state2019'] = df['ER78003'].replace({99: np.nan, 0: np.nan})
df.loc[df['fincome2019'] < 1, 'fincome2019'] = np.nan
df.loc[df['fincome2019'] > 1000000, 'fincome2019'] = np.nan
df['fincome2019'] = np.log(df['fincome2019'])
df['black2019'] = df['black2019'].replace({1: 0, 2: 1, 3: np.nan, 4: np.nan, 5:np.nan, 7: np.nan, 9: np.nan})

# Apply transformations to the 'slamount2019' column
def transform_value(x):
    if x > 9999997:
        return np.nan
    elif x == 0:
        return 0
    else:
        return np.log(x)

df['slamount2019'] = df['slamount2019'].apply(transform_value)

# employment status
df.rename(columns={'ER72164': 'employ2019'}, inplace=True)
df['employ2019'] = df['employ2019'].apply(lambda x: 1 if x == 1 else (np.nan if x == 99 else 0))


# In[16]:


conditions = [
    df['ER76921'].between(1920, 2019),  # Values between 1920 and 2019
    df['ER76921'] == 9996,              # Value is 9996
    df['ER76921'].isin([9998, 9999, 0])    # Value is 9998 or 9999
]

# Define corresponding choices
choices = [
    3,  # College Graduate
    2,  # Still in College
    1   # Did Not Attend College, Drop Out, etc.
]

# Create a new column 'grad2011' with coded values
df['grad2019'] = np.select(conditions, choices, default=0)  # default=0 if none of the conditions are met


# In[17]:


# 2021
df['year2021'] = 2021
df.rename(columns={'ER78017': 'age2021',
'ER78018': 'sex2021',
'ER78031': 'owner2021',
'ER81141': 'parentfstatus2021',                  
'ER81144': 'black2021',
'ER81928': 'mar2021',
'ER81775': 'fincome2021',
'ER80007': 'slwhether2021',
'ER80012': 'slamount2021',
#'ER81168': 'grad2021'
#'ER80012': 'loanamt2021'
}, inplace=True)

df['age2021'] = df['age2021'].replace(999, np.nan)
# df['grad2021'] = df['grad2021'].replace({value: 0 if 1920 <= value <= 2019 else value for value in df['grad2021']})

# Further replacement for specific values
# df['grad2021'] = df['grad2021'].replace({2020:1, 2021: 1,9996: 0,9999: np.nan,0: np.nan})
df['sex2021'] = df['sex2021'].map({1: 0, 2: 1})
df['owner2021'] = df['owner2021'].replace({1: 1, 5: 0, 8: np.nan})
df['slwhether2021'] = df['slwhether2021'].replace({1: 1, 5: 0, 8: np.nan, 9: np.nan})
#df['loanamt2021']=df['loanamt2021'].replace({9999998:np.nan, 9999999:np.nan})
df['parentfstatus2021']=df['parentfstatus2021'].replace({1: 0, 3:0,5:1,8:np.nan,9:np.nan})
#df['parentfstatus2021']=df['parentfstatus2021'].replace({1: 0, 3:1,5:1,8:np.nan,9:np.nan})
df['mar2021'] = df['mar2021'].replace({1:1,2:0,3:0,4:0,5:0,9:np.nan})
df['state2021'] = df['ER34901'].replace({99: np.nan, 0: np.nan})
#df['wcdegree2021'] = df['ER81170'].replace({9: np.nan, 0: np.nan, 5: 0})
#df.rename(columns={'ER78021': 'nchild2021'}, inplace=True)
df.loc[df['fincome2021'] < 1, 'fincome2021'] = np.nan
df.loc[df['fincome2021'] > 1000000, 'fincome2021'] = np.nan
df['fincome2021'] = np.log(df['fincome2021'])
df['black2021'] = df['black2021'].replace({1: 0, 2: 1, 3: np.nan, 4: np.nan, 5:np.nan, 7: np.nan, 9: np.nan})

# Apply transformations to the 'slamount2021' column
def transform_value(x):
    if x > 9999997:
        return np.nan
    elif x == 0:
        return 0
    else:
        return np.log(x)

df['slamount2021'] = df['slamount2021'].apply(transform_value)

# employment status
df.rename(columns={'ER78167': 'employ2021'}, inplace=True)
# Recode values in the 'employ2011' column
df['employ2021'] = df['employ2021'].apply(lambda x: 1 if x == 1 else (np.nan if x == 99 else 0))


# In[18]:


# student loan amount
df.rename(columns={'ER80012': 'slamount2021'}, inplace=True)


# In[19]:


conditions = [
    df['ER81168'].between(1920, 2021),  # Values between 1920 and 2021
    df['ER81168'] == 9996,              # Value is 9996
    df['ER81168'].isin([9998, 9999, 0])    # Value is 9998 or 9999
]

# Define corresponding choices
choices = [
    3,  # College Graduate
    2,  # Still in College
    1   # Did Not Attend College, Drop Out, etc.
]

# Create a new column 'grad2011' with coded values
df['grad2021'] = np.select(conditions, choices, default=0)  # default=0 if none of the conditions are met

print(df['grad2021'].value_counts(normalize=True) * 100)


# In[20]:


df['id'] = (df['ER30001'] * 1000) + df['ER30002']


# In[21]:


# RESHAPE TO LONG FORMAT
# Define identifier and value variables
id_vars = ['id']
value_vars = ['age', 'sex', 'owner', 'parentfstatus', 'black', 'mar', 'fincome', 'slwhether', 'state', 'grad', 'slamount', 'employ', 'head']

# Reshape from wide to long format
long_data = pd.wide_to_long(df, stubnames=value_vars, i=id_vars, j='year', sep='').reset_index()


# In[22]:


# LOAD AND MERGE WEALTH DATA
import numpy as np

# Load wealth file
wealth = pd.read_excel("J356054_copy.xlsx")

# Create id variable (same as main data)
wealth['id'] = (wealth['ER30001'] * 1000) + wealth['ER30002']

# Rename wealth variables to include year suffix
wealth = wealth.rename(columns={
    'ER52392': 'wealth1_2011',
    'ER58209': 'wealth1_2013',
    'ER65406': 'wealth1_2015',
    'ER71483': 'wealth1_2017',
    'ER77509': 'wealth1_2019',
    'ER81836': 'wealth1_2021',
    'ER85690': 'wealth1_2023',
    'ER52394': 'wealth2_2011',
    'ER58211': 'wealth2_2013',
    'ER65408': 'wealth2_2015',
    'ER71485': 'wealth2_2017',
    'ER77511': 'wealth2_2019',
    'ER81838': 'wealth2_2021',
    'ER85692': 'wealth2_2023'
})

# Select only id and wealth variables
wealth_cols = ['id'] + [col for col in wealth.columns if col.startswith('wealth')]
wealth = wealth[wealth_cols]

# Reshape wealth to long format
wealth_long = pd.wide_to_long(
    wealth,
    stubnames=['wealth1', 'wealth2'],
    i='id',
    j='year',
    sep='_',
    suffix=r'\d+'
).reset_index()

# Convert year to integer
wealth_long['year'] = wealth_long['year'].astype(int)

# Merge wealth into long_data
long_data = long_data.merge(
    wealth_long,
    on=['id', 'year'],
    how='left',
    validate='m:1'
)


# In[23]:


# Method 1: Simple log transformation (only for positive values)
long_data['log_wealth1'] = np.nan
mask_wealth1 = long_data['wealth1'] > 0
long_data.loc[mask_wealth1, 'log_wealth1'] = np.log(long_data.loc[mask_wealth1, 'wealth1'])

long_data['log_wealth2'] = np.nan
mask_wealth2 = long_data['wealth2'] > 0
long_data.loc[mask_wealth2, 'log_wealth2'] = np.log(long_data.loc[mask_wealth2, 'wealth2'])


# In[24]:


# Cap extreme values (similar to your income capping at 1,000,000)
long_data.loc[long_data['wealth1'] > 1000000, 'wealth1'] = np.nan
long_data.loc[long_data['wealth2'] > 1000000, 'wealth2'] = np.nan


# In[25]:


# Function to process slamount
def process_slamount(value):
    if 1 <= value <= 9999997 or value == 0:
        return value
    elif value in [9999998, 9999999]:
        return np.nan  # Mark as missing (N/A)
    else:
        return value  # Keep the original value if it's outside the specified range

# Apply the function to the 'slamount' column
long_data['slamount'] = long_data['slamount'].apply(process_slamount)


# In[26]:


# Merge with Housing state data

# Load the HPI_PO_state.xls file
hpi_data = pd.read_excel('HPI_PO_state.xls')

# Filter the HPI data to only include rows where qtr equals 4
hpi_filtered = hpi_data[hpi_data['qtr'] == 4]

# Merge the 'result' DataFrame with the filtered HPI data based on 'state' and 'year'
result = pd.merge(long_data, hpi_filtered, how='left', on=['state', 'year'])

# Assuming 'index_sa' is the column in HPI_PO_state.xls that you're interested in,
# create a new column in the merged DataFrame to store this data
result['houseprice'] = result['index_sa']


# In[27]:


result['wealth1_change'] = result.groupby('id')['wealth1'].diff().fillna(0)


# In[28]:


# Loop through each column in the result DataFrame to identify and display categories for categorical variables
for column in result.columns:
    if result[column].dtype == 'object' or len(result[column].unique()) < 20:  # Common heuristic for identifying categorical data
        # Print unique values for categorical data
        unique_values = result[column].unique()
        #print(f"Categories in {column}: {unique_values}\n")


# In[29]:


# Sort the dataframe by 'id' and 'year' to ensure proper comparison between waves
result = result.sort_values(by=['id', 'year'])

# Marital Status Change
result['marital_status_change'] = result.groupby('id')['mar'].diff().fillna(0)
result['marital_status_change'] = np.where(result['marital_status_change'] != 0, 1, 0)

# Income Change
result['income_change'] = result.groupby('id')['fincome'].diff().fillna(0)

# Apply log transformation safely (add small constant to avoid log(0))
result['income_change_log'] = np.log(result['income_change'].abs() + 1e-10) * np.sign(result['income_change'])

# Number of Children Change
# result['children_change'] = result.groupby('id')['nchild'].diff().fillna(0)

# Change in hourse price
result['houseprice_change'] = result.groupby('id')['houseprice'].diff().fillna(0)


# In[30]:


result['wealth1change'] = result.groupby('id')['wealth1'].diff().fillna(0)


# In[31]:


# Apply log transformation safely (add small constant to avoid log(0))
result['wealth1change_log'] = np.log(result['wealth1change'].abs() + 1e-10) * np.sign(result['wealth1change'])


# In[32]:


state_tuition_df = pd.read_excel("StateTuition.xlsx")


# In[33]:


# merge result data with tuition data. We treat tuition as an iv.

merged_df = result.merge(state_tuition_df, on='state', how='left')


# In[34]:


merged_df_cleaned = merged_df.dropna()

#print(merged_df_cleaned)


# In[35]:


# Replace missing values in the 'owner' column with 0 and sort data
merged_df = merged_df.copy()
merged_df['owner'] = merged_df['owner'].fillna(0)
merged_df = merged_df.sort_values(by=['id', 'year']).reset_index(drop=True)

# Vectorized owner transition: 0 -> 1 within each id
prev_owner = merged_df.groupby('id')['owner'].shift(1)
merged_df['OwnerChange'] = ((merged_df['owner'] == 1) & (prev_owner == 0)).astype(int)


# In[36]:


# Remove rows after the owner transitions to 1 for each ID
def filter_rows(df):
    filtered_rows = []
    for id_value in df['id'].unique():
        id_df = df[df['id'] == id_value]
        if id_df['OwnerChange'].sum() > 0:
            transition_year = id_df[id_df['OwnerChange'] == 1]['year'].values[0]
            id_df = id_df[id_df['year'] <= transition_year]
        filtered_rows.append(id_df)
    return pd.concat(filtered_rows)

# Apply the filter function
filtered_df = filter_rows(merged_df)


# In[37]:


# Create a new DataFrame including only rows where 'black' is not missing
filtered_df_not_missing_black = filtered_df[filtered_df['black'].notna()]


# In[38]:


# test non zero quantile 

# Filter out zero values in 'slamount' before ranking and quantile assignment
non_zero_df = filtered_df_not_missing_black[filtered_df_not_missing_black['slamount'] != 0].copy()

# Rank the data
non_zero_df['rank'] = non_zero_df['slamount'].rank(method='first')

# Apply qcut on the ranked data for non-zero values only
non_zero_df['quantile_dummy'] = pd.qcut(non_zero_df['rank'], q=4, labels=False)

# Increment the quantile labels by 1 to change them from 0,1,2,3 to 1,2,3,4
non_zero_df['quantile_dummy'] = non_zero_df['quantile_dummy'] + 1

# Calculate the mean and standard deviation of 'slamount' for each quantile
quantile_stats_nonzero = non_zero_df.groupby('quantile_dummy')['slamount'].agg(['mean', 'std'])


# In[39]:


# Filter out zero values in 'slamount' before ranking and quantile assignment
non_zero_df = filtered_df_not_missing_black[filtered_df_not_missing_black['slamount'] != 0].copy()

# Rank the data
non_zero_df['rank'] = non_zero_df['slamount'].rank(method='first')

# Apply qcut on the ranked data for non-zero values only
non_zero_df['quantile_dummy'] = pd.qcut(non_zero_df['rank'], q=4, labels=False)

# Increment the quantile labels by 1 to change them from 0,1,2,3 to 1,2,3,4
non_zero_df['quantile_dummy'] = non_zero_df['quantile_dummy'] + 1

# Calculate statistics including min and max for each quantile
quantile_stats_nonzero = non_zero_df.groupby('quantile_dummy')['slamount'].agg(['mean', 'std', 'min', 'max'])


# In[40]:


# Calculate the mean and standard deviation of 'slamount' for each quantile within each 'black' group
quantile_stats_by_black = non_zero_df.groupby(['black', 'quantile_dummy'])['slamount'].agg(['mean', 'std'])


# In[41]:


# Create a main dataframe copy to avoid SettingWithCopyWarning
main_df = filtered_df_not_missing_black.copy()

# Create a 'quantile_dummy' column in the main dataframe
# Initialize with 0 to represent those with zero student loan amounts
main_df['quantile_dummy'] = 0

# Create a dictionary to map indices to quantile values
index_quantile_map = non_zero_df['quantile_dummy'].to_dict()

# Update the quantile_dummy values for non-zero loan amounts
for idx, value in index_quantile_map.items():
    if idx in main_df.index:
        main_df.at[idx, 'quantile_dummy'] = value

# Convert quantile_dummy to categorical
main_df['quantile_dummy'] = main_df['quantile_dummy'].astype('category')

# Full model: 
formula = ("OwnerChange ~ fincome + age + C(sex) + C(grad) + C(parentfstatus) + C(black) + "
           "C(mar) + houseprice + houseprice_change + year + C(marital_status_change) + "
           "income_change_log + C(employ) + C(quantile_dummy) + C(quantile_dummy):C(grad) + log_wealth1 + wealth1change_log")

# Fit the model
model = smf.gee(formula, 
                groups=main_df['id'], 
                data=main_df, 
                family=sm.families.Binomial()).fit()

# Print results
print(model.summary())# Filter out zero values in 'slamount' before ranking and quantile assignment


# In[42]:


# Check the unique values and distribution of quantile_dummy
print("Unique values in quantile_dummy:")
print(main_df['quantile_dummy'].unique())
print("\nValue counts:")
print(main_df['quantile_dummy'].value_counts().sort_index())
print("\nData type:", main_df['quantile_dummy'].dtype)
print("\nCategories:", main_df['quantile_dummy'].cat.categories.tolist())


# In[43]:


# Check the outcome (OwnerChange) distribution by quantile_dummy
print("=" * 80)
print("OUTCOME DISTRIBUTION BY QUANTILE DUMMY")
print("=" * 80)

for q in sorted(main_df['quantile_dummy'].cat.categories):
    subset = main_df[main_df['quantile_dummy'] == q]
    total = len(subset)
    transitions = subset['OwnerChange'].sum()
    no_transitions = total - transitions
    pct_transition = (transitions / total * 100) if total > 0 else 0
    
    print(f"\nQuantile {q}:")
    print(f"  Total observations: {total}")
    print(f"  Homeownership transitions: {transitions}")
    print(f"  No transitions: {no_transitions}")
    print(f"  % with transitions: {pct_transition:.2f}%")

# Crosstab for clearer view
print("\n" + "=" * 80)
print("CROSSTAB: Outcome × Quantile")
print("=" * 80)
crosstab = pd.crosstab(main_df['quantile_dummy'], main_df['OwnerChange'], margins=True)
print(crosstab)


# In[44]:


# Extract and display just the quantile_dummy coefficients
print("\n" + "=" * 80)
print("QUANTILE COEFFICIENTS FROM MODEL")
print("=" * 80)

coefs = model.params
pvals = model.pvalues
conf_int = model.conf_int()

# Find rows with 'quantile_dummy' in the name
quantile_rows = [idx for idx in coefs.index if 'quantile_dummy' in str(idx)]

print("\nQuantile Coefficients:")
for row in quantile_rows:
    coef_val = coefs[row]
    pval = pvals[row]
    ci_lower = conf_int.loc[row, 0] if row in conf_int.index else np.nan
    ci_upper = conf_int.loc[row, 1] if row in conf_int.index else np.nan
    
    print(f"\n{row}:")
    print(f"  Coefficient: {coef_val}")
    print(f"  P-value: {pval}")
    print(f"  95% CI: [{ci_lower}, {ci_upper}]")

# Check if there are numerical issues
print("\n" + "=" * 80)
print("MODEL CONVERGENCE CHECK")
print("=" * 80)
print(f"Model converged: {getattr(model, 'converged', 'N/A')}")

fit_history = getattr(model, 'fit_history', {})
if isinstance(fit_history, dict):
    num_iterations = fit_history.get('iteration', fit_history.get('iterations', 'N/A'))
else:
    num_iterations = 'N/A'

print(f"Number of iterations: {num_iterations}")
print(f"Log-likelihood: {getattr(model, 'llf', np.nan)}")


# In[45]:


# Check the interaction: Q4 × Education
print("\n" + "=" * 80)
print("Q4 × EDUCATION CROSS-TABULATION")
print("=" * 80)

q4_data = main_df[main_df['quantile_dummy'] == 4.0]
print(f"\nTotal Q4 observations: {len(q4_data)}")

# Check by education and outcome
print("\nBy Education Level:")
for grad_val in sorted(q4_data['grad'].dropna().unique()):
    subset = q4_data[q4_data['grad'] == grad_val]
    total = len(subset)
    transitions = subset['OwnerChange'].sum()
    pct = (transitions / total * 100) if total > 0 else 0
    print(f"\n  grad={grad_val}: {total} obs, {transitions} transitions ({pct:.1f}%)")

# Check Q4 × College Grad specifically
print("\n" + "=" * 80)
print("Q4 × COLLEGE GRAD (grad=2)")
print("=" * 80)
q4_college = q4_data[q4_data['grad'] == 2]
print(f"Total: {len(q4_college)}")
print(f"Homeownership transitions: {q4_college['OwnerChange'].sum()}")
print(f"No transitions: {len(q4_college) - q4_college['OwnerChange'].sum()}")

# This might be the perfect separation
if len(q4_college) > 0 and q4_college['OwnerChange'].sum() == 0:
    print("\n⚠️  PERFECT SEPARATION: All Q4 × College Grad have NO transitions!")
elif len(q4_college) > 0 and q4_college['OwnerChange'].sum() == len(q4_college):
    print("\n⚠️  PERFECT SEPARATION: All Q4 × College Grad HAVE transitions!")


# In[46]:


# Regression WITHOUT interactions
print("\n" + "=" * 80)
print("MODEL WITHOUT INTERACTIONS")
print("=" * 80)

# Formula without interactions
formula_no_interaction = ("OwnerChange ~ fincome + age + C(sex) + C(grad) + C(parentfstatus) + C(black) + "
                          "C(mar) + houseprice + houseprice_change + year + C(marital_status_change) + "
                          "income_change_log + C(employ) + C(quantile_dummy) + log_wealth1 + wealth1change_log")

# Fit the model without interactions
model_no_int = smf.gee(formula_no_interaction, 
                        groups=main_df['id'], 
                        data=main_df, 
                        family=sm.families.Binomial()).fit()

# Print results
print(model_no_int.summary())


# In[47]:


# Extract quantile coefficients from NO-INTERACTION model
print("\n" + "=" * 80)
print("QUANTILE DUMMY COEFFICIENTS - NO INTERACTION MODEL")
print("=" * 80)

coefs_no_int = model_no_int.params
pvals_no_int = model_no_int.pvalues

quantile_rows = [idx for idx in coefs_no_int.index if 'quantile_dummy' in str(idx) and ':' not in str(idx)]

comparison_df = pd.DataFrame({
    'Quantile': [],
    'Coefficient': [],
    'P-value': [],
    'Significant': []
})

for row in quantile_rows:
    quantile = str(row).replace('C(quantile_dummy)[T.', '').replace(']', '')
    coef_val = coefs_no_int[row]
    pval = pvals_no_int[row]
    sig = 'Yes' if pval < 0.05 else 'No' if not np.isnan(pval) else 'NaN'
    
    print(f"\n{row}:")
    print(f"  Coefficient: {coef_val:.6f}")
    print(f"  P-value: {pval}")
    print(f"  Odds Ratio: {np.exp(coef_val):.4f}")
    print(f"  Significant (p<0.05): {sig}")

# Compare Q4 between models
print("\n" + "=" * 80)
print("COMPARISON: Q4 WITH vs WITHOUT INTERACTIONS")
print("=" * 80)
print(f"\nWITH interactions:")
print(f"  Q4 Coefficient: {model.params['C(quantile_dummy)[T.4.0]']:.6f}")
print(f"  Q4 P-value: {model.pvalues['C(quantile_dummy)[T.4.0]']}")

print(f"\nWITHOUT interactions:")
print(f"  Q4 Coefficient: {model_no_int.params['C(quantile_dummy)[T.4.0]']:.6f}")
print(f"  Q4 P-value: {model_no_int.pvalues['C(quantile_dummy)[T.4.0]']}")
print(f"  Q4 Odds Ratio: {np.exp(model_no_int.params['C(quantile_dummy)[T.4.0]']):.4f}")


# In[48]:


# Create a formatted regression table for NO INTERACTION model
print("\n" + "=" * 100)
print("REGRESSION TABLE - MODEL WITHOUT INTERACTIONS")
print("=" * 100)

# Extract coefficients, p-values, and confidence intervals
coefs = model_no_int.params
pvals = model_no_int.pvalues
conf_int = model_no_int.conf_int()
odds_ratios = np.exp(coefs)

# Create a dataframe with all results
results_table = pd.DataFrame({
    'Coefficient': coefs,
    'Std Err': model_no_int.bse,
    'P-value': pvals,
    'Odds Ratio': odds_ratios,
    '95% CI Lower': np.exp(conf_int[0]),
    '95% CI Upper': np.exp(conf_int[1])
})

# Format for display
results_table['Coefficient'] = results_table['Coefficient'].apply(lambda x: f"{x:.6f}")
results_table['Std Err'] = results_table['Std Err'].apply(lambda x: f"{x:.6f}")
results_table['P-value'] = results_table['P-value'].apply(lambda x: f"{x:.4f}" if not np.isnan(x) else "NaN")
results_table['Odds Ratio'] = results_table['Odds Ratio'].apply(lambda x: f"{x:.4f}")
results_table['95% CI Lower'] = results_table['95% CI Lower'].apply(lambda x: f"{x:.4f}")
results_table['95% CI Upper'] = results_table['95% CI Upper'].apply(lambda x: f"{x:.4f}")

print(results_table.to_string())

# Save to CSV
results_table.to_csv('regression_no_interaction_results.csv')
print("\n✓ Saved to: regression_no_interaction_results.csv")


# In[49]:


# Show raw slamount values by quantile
print("\n" + "=" * 100)
print("RAW STUDENT LOAN AMOUNT (slamount) BY QUANTILE")
print("=" * 100)

slamount_stats = main_df.groupby('quantile_dummy')['slamount'].agg([
    'count', 'mean', 'median', 'std', 'min', 'max'
]).round(2)

print("\n")
print(slamount_stats.to_string())

# More detailed breakdown
print("\n" + "=" * 100)
print("DETAILED BREAKDOWN BY QUANTILE")
print("=" * 100)

for q in sorted(main_df['quantile_dummy'].cat.categories):
    data = main_df[main_df['quantile_dummy'] == q]['slamount']
    print(f"\nQuantile {q}:")
    print(f"  Count: {len(data)}")
    print(f"  Min: ${data.min():,.2f}")
    print(f"  25th percentile: ${data.quantile(0.25):,.2f}")
    print(f"  Median: ${data.median():,.2f}")
    print(f"  Mean: ${data.mean():,.2f}")
    print(f"  75th percentile: ${data.quantile(0.75):,.2f}")
    print(f"  Max: ${data.max():,.2f}")
    print(f"  Std Dev: ${data.std():,.2f}")

# Save to CSV
slamount_stats.to_csv('slamount_by_quantile_stats.csv')
print("\n✓ Saved to: slamount_by_quantile_stats.csv")


# In[50]:


# Visualization of slamount by quantile
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Box plot
ax1 = axes[0]
main_df.boxplot(column='slamount', by='quantile_dummy', ax=ax1)
ax1.set_title('Distribution of Student Loan Amount by Quantile (Log Scale)')
ax1.set_xlabel('Quantile')
ax1.set_ylabel('Student Loan Amount (Log Scale)')
ax1.get_figure().suptitle('')  # Remove the automatic title

# Bar plot of means
ax2 = axes[1]
means = main_df.groupby('quantile_dummy')['slamount'].mean()
quantile_labels = ['Zero Debt', 'Q1 (Low)', 'Q2 (Med-Low)', 'Q3 (Med-High)', 'Q4 (High)']
colors = ['gray', '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
bars = ax2.bar(range(len(means)), means, color=colors, edgecolor='black', linewidth=1.5)
ax2.set_xticks(range(len(means)))
ax2.set_xticklabels(quantile_labels, rotation=45, ha='right')
ax2.set_ylabel('Mean Student Loan Amount')
ax2.set_title('Mean Student Loan Amount by Quantile')
ax2.grid(axis='y', alpha=0.3)

# Add value labels on bars
for i, (bar, val) in enumerate(zip(bars, means)):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2, 
             f'${val:.2f}', ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.savefig('slamount_by_quantile_visualization.png', dpi=300, bbox_inches='tight')
plt.show()

print("\n✓ Visualization saved to: slamount_by_quantile_visualization.png")


# In[51]:


# Convert log-transformed slamount back to ACTUAL DOLLAR AMOUNTS
print("\n" + "=" * 100)
print("ACTUAL STUDENT LOAN AMOUNTS (Converted from Log Scale)")
print("=" * 100)

# Create actual dollar amounts by exponentiating
actual_slamount_stats = pd.DataFrame()

for q in sorted(main_df['quantile_dummy'].cat.categories):
    data = main_df[main_df['quantile_dummy'] == q]['slamount']
    
    # Convert from log to actual by exponentiating
    actual_data = np.exp(data)
    
    actual_slamount_stats = pd.concat([actual_slamount_stats, pd.DataFrame({
        'Quantile': [f"{int(q)}"],
        'Count': [len(data)],
        'Min': [f"${actual_data.min():,.2f}"],
        'Q1 (25th)': [f"${actual_data.quantile(0.25):,.2f}"],
        'Median': [f"${actual_data.median():,.2f}"],
        'Mean': [f"${actual_data.mean():,.2f}"],
        'Q3 (75th)': [f"${actual_data.quantile(0.75):,.2f}"],
        'Max': [f"${actual_data.max():,.2f}"],
        'Std Dev': [f"${actual_data.std():,.2f}"]
    })])

print("\n")
print(actual_slamount_stats.to_string(index=False))

# More detailed numerical breakdown
print("\n" + "=" * 100)
print("DETAILED ACTUAL DOLLAR AMOUNTS BY QUANTILE")
print("=" * 100)

for q in sorted(main_df['quantile_dummy'].cat.categories):
    data = main_df[main_df['quantile_dummy'] == q]['slamount']
    actual_data = np.exp(data)
    
    if q == 0:
        label = "Q0 (No Debt)"
    else:
        label = f"Q{int(q)}"
    
    print(f"\n{label}:")
    print(f"  Observations: {len(data)}")
    print(f"  Min: ${actual_data.min():,.2f}")
    print(f"  25th percentile: ${actual_data.quantile(0.25):,.2f}")
    print(f"  Median: ${actual_data.median():,.2f}")
    print(f"  Mean: ${actual_data.mean():,.2f}")
    print(f"  75th percentile: ${actual_data.quantile(0.75):,.2f}")
    print(f"  Max: ${actual_data.max():,.2f}")
    print(f"  Std Dev: ${actual_data.std():,.2f}")

# Save actual amounts to CSV
actual_amounts_export = pd.DataFrame()
for q in sorted(main_df['quantile_dummy'].cat.categories):
    data = main_df[main_df['quantile_dummy'] == q]['slamount']
    actual_data = np.exp(data)
    
    actual_amounts_export = pd.concat([actual_amounts_export, pd.DataFrame({
        'Quantile': [int(q)],
        'Count': [len(data)],
        'Min': [actual_data.min()],
        'Q1_25th': [actual_data.quantile(0.25)],
        'Median': [actual_data.median()],
        'Mean': [actual_data.mean()],
        'Q3_75th': [actual_data.quantile(0.75)],
        'Max': [actual_data.max()],
        'Std_Dev': [actual_data.std()]
    })])

actual_amounts_export.to_csv('slamount_actual_dollars_by_quantile.csv', index=False)
print("\n✓ Saved to: slamount_actual_dollars_by_quantile.csv")


# In[52]:


# Visualization of ACTUAL DOLLAR AMOUNTS by quantile
import matplotlib.pyplot as plt

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Prepare data
quantile_labels = ['Q0\n(No Debt)', 'Q1\n(Low)', 'Q2\n(Med-Low)', 'Q3\n(Med-High)', 'Q4\n(High)']
colors = ['#808080', '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']

# Plot 1: Box plot (excluding Q0 for better visualization of borrowers)
ax1 = axes[0, 0]
borrower_data = [np.exp(main_df[main_df['quantile_dummy'] == q]['slamount'].values) 
                  for q in sorted(main_df['quantile_dummy'].cat.categories) if q != 0]
bp = ax1.boxplot(borrower_data, labels=['Q1', 'Q2', 'Q3', 'Q4'], patch_artist=True)
for patch, color in zip(bp['boxes'], colors[1:]):
    patch.set_facecolor(color)
ax1.set_ylabel('Student Loan Amount ($)', fontsize=11, fontweight='bold')
ax1.set_title('Distribution of Student Loan Amounts\n(Borrowers Only)', fontsize=12, fontweight='bold')
ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1000:.0f}K'))
ax1.grid(axis='y', alpha=0.3)

# Plot 2: Mean amounts for all quantiles
ax2 = axes[0, 1]
means = [np.exp(main_df[main_df['quantile_dummy'] == q]['slamount']).mean() 
         for q in sorted(main_df['quantile_dummy'].cat.categories)]
bars = ax2.bar(range(len(means)), means, color=colors, edgecolor='black', linewidth=1.5)
ax2.set_xticks(range(len(means)))
ax2.set_xticklabels(quantile_labels)
ax2.set_ylabel('Mean Student Loan Amount ($)', fontsize=11, fontweight='bold')
ax2.set_title('Mean Student Loan Amount by Quantile', fontsize=12, fontweight='bold')
ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1000:.0f}K'))
ax2.grid(axis='y', alpha=0.3)

# Add value labels on bars
for i, (bar, val) in enumerate(zip(bars, means)):
    if val > 1000:
        label = f'${val/1000:.1f}K'
    else:
        label = f'${val:.0f}'
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(means)*0.02, 
             label, ha='center', va='bottom', fontweight='bold', fontsize=10)

# Plot 3: Median amounts
ax3 = axes[1, 0]
medians = [np.exp(main_df[main_df['quantile_dummy'] == q]['slamount']).median() 
           for q in sorted(main_df['quantile_dummy'].cat.categories)]
bars = ax3.bar(range(len(medians)), medians, color=colors, edgecolor='black', linewidth=1.5)
ax3.set_xticks(range(len(medians)))
ax3.set_xticklabels(quantile_labels)
ax3.set_ylabel('Median Student Loan Amount ($)', fontsize=11, fontweight='bold')
ax3.set_title('Median Student Loan Amount by Quantile', fontsize=12, fontweight='bold')
ax3.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1000:.0f}K'))
ax3.grid(axis='y', alpha=0.3)

# Add value labels on bars
for i, (bar, val) in enumerate(zip(bars, medians)):
    if val > 1000:
        label = f'${val/1000:.1f}K'
    else:
        label = f'${val:.0f}'
    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(medians)*0.02, 
             label, ha='center', va='bottom', fontweight='bold', fontsize=10)

# Plot 4: Range visualization (min to max)
ax4 = axes[1, 1]
mins = []
maxs = []
for q in sorted(main_df['quantile_dummy'].cat.categories):
    data = np.exp(main_df[main_df['quantile_dummy'] == q]['slamount'])
    mins.append(data.min())
    maxs.append(data.max())

ranges = [m - n for m, n in zip(maxs, mins)]
y_pos = range(len(quantile_labels))

# Create stacked bar showing range
ax4.barh(y_pos, ranges, left=mins, color=colors, edgecolor='black', linewidth=1.5, alpha=0.7)

# Add min and max labels
for i, (min_val, max_val) in enumerate(zip(mins, maxs)):
    if min_val > 1000:
        min_label = f'${min_val/1000:.1f}K'
    else:
        min_label = f'${min_val:.0f}'
    
    if max_val > 1000:
        max_label = f'${max_val/1000:.0f}K'
    else:
        max_label = f'${max_val:.0f}'
    
    ax4.text(min_val, i, min_label, ha='right', va='center', fontweight='bold', fontsize=9)
    ax4.text(max_val, i, max_label, ha='left', va='center', fontweight='bold', fontsize=9)

ax4.set_yticks(y_pos)
ax4.set_yticklabels(quantile_labels)
ax4.set_xlabel('Student Loan Amount ($)', fontsize=11, fontweight='bold')
ax4.set_title('Range of Student Loan Amounts\n(Min to Max)', fontsize=12, fontweight='bold')
ax4.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1000:.0f}K'))
ax4.grid(axis='x', alpha=0.3)

plt.suptitle('Student Loan Amount Analysis by Quantile (Actual Dollar Amounts)', 
             fontsize=14, fontweight='bold', y=1.00)
plt.tight_layout()
plt.savefig('slamount_actual_dollars_visualization.png', dpi=300, bbox_inches='tight')
plt.show()

print("\n✓ Visualization saved to: slamount_actual_dollars_visualization.png")


# Modeling

# In[53]:


# Break down by race
# Get model components
coefficients = model.params
p_values = model.pvalues
design_matrix = model.model.exog
variable_names = model.model.exog_names
cov_matrix = model.cov_params()

# Calculate odds ratios (numerically stable)
odds_ratios = np.exp(np.clip(coefficients, -700, 700))

# Calculate 95% confidence intervals for odds ratios
conf_int = model.conf_int()
odds_ratio_ci_lower = np.exp(np.clip(conf_int[0], -700, 700))
odds_ratio_ci_upper = np.exp(np.clip(conf_int[1], -700, 700))

# Calculate standard errors for odds ratios (using delta method)
# For logistic regression, SE(OR) = OR * SE(coefficient)
diag_cov = np.diag(cov_matrix)
coef_std_errors = np.sqrt(np.maximum(diag_cov, 0))
odds_ratio_std_errors = odds_ratios * coef_std_errors

# Function to add significance stars
def add_stars(p_value):
    if p_value < 0.01:
        return "***"
    elif p_value < 0.05:
        return "**"
    elif p_value < 0.1:
        return "*"
    else:
        return ""


# In[54]:


# Calculate AIC and BIC
aic = model.aic
bic = model.bic
print(f"AIC: {aic}")
print(f"BIC: {bic}")

# Calculate Pseudo R-squared
ll_null = model.llnull  # Log-likelihood of the null model
ll_model = model.llf    # Log-likelihood of the fitted model
pseudo_r2 = 1 - (ll_model / ll_null)
print(f"Pseudo R-squared: {pseudo_r2}")


# In[55]:


# Step 1: Split the data by race
black_group = main_df[main_df['black'] == 1]
white_group = main_df[main_df['black'] == 0]

# Step 2: Run separate regressions for Black and White groups
# Fit the model for the Black group
black_model = smf.gee(formula, 
                      groups=black_group['id'], 
                      data=black_group, 
                      family=sm.families.Binomial()).fit()

# Fit the model for the White group
white_model = smf.gee(formula, 
                      groups=white_group['id'], 
                      data=white_group, 
                      family=sm.families.Binomial()).fit()

# Step 3: Function to process model results with stars
def process_model_results(model, group_name):
    # Get model components
    coefficients = model.params
    p_values = model.pvalues
    variable_names = model.model.exog_names
    cov_matrix = model.cov_params()
    
    # Calculate odds ratios
    odds_ratios = np.exp(coefficients)
    
    # Calculate 95% confidence intervals for odds ratios
    conf_int = model.conf_int()
    odds_ratio_ci_lower = np.exp(conf_int[0])
    odds_ratio_ci_upper = np.exp(conf_int[1])
    
    # Function to add significance stars
    def add_stars(p_value):
        if p_value < 0.01:
            return "***"
        elif p_value < 0.05:
            return "**"
        elif p_value < 0.1:
            return "*"
        else:
            return ""
    
    # Create summary table
    summary_table = pd.DataFrame({
        'Predictor': variable_names,
        'Coefficient': coefficients,
        'Coef_P-Value': p_values,
        'Coef_Stars': [add_stars(p) for p in p_values],
        'Odds Ratio': odds_ratios,
        'OR_CI_Lower': odds_ratio_ci_lower,
        'OR_CI_Upper': odds_ratio_ci_upper
    })
    
    # Format the table
    summary_table['Coef_P-Value'] = summary_table['Coef_P-Value'].apply(lambda x: f"{x:.3f}")
    summary_table['Coefficient'] = summary_table['Coefficient'].apply(lambda x: f"{x:.3f}")
    summary_table['Odds Ratio'] = summary_table['Odds Ratio'].apply(lambda x: f"{x:.3f}")
    summary_table['OR_CI_Lower'] = summary_table['OR_CI_Lower'].apply(lambda x: f"{x:.3f}")
    summary_table['OR_CI_Upper'] = summary_table['OR_CI_Upper'].apply(lambda x: f"{x:.3f}")
    
    # Create confidence interval string
    summary_table['CI_95'] = summary_table.apply(
        lambda row: f"({row['OR_CI_Lower']}-{row['OR_CI_Upper']})", axis=1)
    
    # Create display versions with stars
    summary_table['Coefficient_with_stars'] = summary_table['Coefficient'] + summary_table['Coef_Stars']
    summary_table['Odds_Ratio_with_stars'] = summary_table['Odds Ratio'] + summary_table['Coef_Stars']
    
    # Save the full table to CSV
    summary_table.to_csv(f"model_{group_name}_odds_ratio_summary.csv", index=False)
    

    
    return summary_table

# Step 4: Process and display results for both groups
black_results = process_model_results(black_model, "Black")
white_results = process_model_results(white_model, "White")

# Step 5: Create a combined table to compare groups
comparison_table = pd.DataFrame()
comparison_table['Predictor'] = black_results['Predictor']
comparison_table['Black_Coefficient'] = black_results['Coefficient_with_stars']
comparison_table['Black_Odds_Ratio'] = black_results['Odds_Ratio_with_stars']
comparison_table['Black_CI_95'] = black_results['CI_95']
comparison_table['White_Coefficient'] = white_results['Coefficient_with_stars']
comparison_table['White_Odds_Ratio'] = white_results['Odds_Ratio_with_stars']
comparison_table['White_CI_95'] = white_results['CI_95']

# Display and save comparison
print("Comparison of Black and White Groups:")
print(comparison_table)
# comparison_table.to_csv("race_odds_ratio_comparison.csv", index=False)


# Decomposition

# In[56]:


import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import statsmodels.api as sm

# Split data
#black_group = filtered_df_not_missing_black[filtered_df_not_missing_black['black'] == 1].copy()
#white_group = filtered_df_not_missing_black[filtered_df_not_missing_black['black'] == 0].copy()

# Formula 
formula = """OwnerChange ~ fincome + age + C(sex) + C(grad) + C(parentfstatus) + 
           C(mar) + houseprice + houseprice_change + year + 
           C(marital_status_change) + income_change_log + C(employ) + C(quantile_dummy) +
           wealth1change_log + log_wealth1 +
           C(quantile_dummy):C(grad)"""

# Fit models
black_model = smf.gee(formula, groups=black_group['id'], data=black_group, family=sm.families.Binomial()).fit()
white_model = smf.gee(formula, groups=white_group['id'], data=white_group, family=sm.families.Binomial()).fit()

# Get coefficient names
coef_names = black_model.params.index

# Calculate means for variables
means_black = pd.Series()
means_white = pd.Series()

continuous_vars = ['fincome', 'age', 'houseprice', 'houseprice_change', 'year', 'income_change_log', 'log_wealth1','wealth1change_log']
categorical_vars = ['sex', 'grad', 'parentfstatus', 'mar', 'marital_status_change', 'employ', 'quantile_dummy']
interaction_vars = [col for col in coef_names if ':' in col]

for var in continuous_vars:
   means_black[var] = black_group[var].mean()
   means_white[var] = white_group[var].mean()

for var in categorical_vars:
   for val in black_group[var].unique():
       colname = f"C({var})[T.{val}]"
       if colname in coef_names:
           means_black[colname] = (black_group[var] == val).mean()
           means_white[colname] = (white_group[var] == val).mean()

# Handle interaction terms
for var in interaction_vars:
   var1, var2 = var.split(':')
   var1_val = var1.split('T.')[1][:-1]  # Extract value after T. and remove ]
   var2_val = var2.split('T.')[1][:-1]
   var1_name = var1.split('[')[0]
   var2_name = var2.split('[')[0]
   
   means_black[var] = ((black_group[var1_name.replace('C(', '').replace(')', '')] == float(var1_val)) & 
                      (black_group[var2_name.replace('C(', '').replace(')', '')] == float(var2_val))).mean()
   means_white[var] = ((white_group[var1_name.replace('C(', '').replace(')', '')] == float(var1_val)) & 
                      (white_group[var2_name.replace('C(', '').replace(')', '')] == float(var2_val))).mean()

# Calculate decomposition components
decomposition_details = {}
for var in coef_names:
   if var in means_black.index and var in means_white.index:
       endowments = (means_white[var] - means_black[var]) * white_model.params[var]
       coefficients = means_black[var] * (white_model.params[var] - black_model.params[var])
       interaction = (means_white[var] - means_black[var]) * (white_model.params[var] - black_model.params[var])
       
       decomposition_details[var] = {
           'Endowments': endowments,
           'Coefficients': coefficients,
           'Interaction': interaction
       }

# Create DataFrame and calculate total gap
decomposition_df = pd.DataFrame(decomposition_details).T
total_gap = abs(black_group['OwnerChange'].mean() - white_group['OwnerChange'].mean())

# Calculate percentages
decomposition_df['Endowments (%)'] = decomposition_df['Endowments'] / total_gap * 100
decomposition_df['Coefficients (%)'] = decomposition_df['Coefficients'] / total_gap * 100
decomposition_df['Interaction (%)'] = decomposition_df['Interaction'] / total_gap * 100

# Group variables
groups = {
   'Demographics': [col for col in decomposition_df.index if any(x in col.lower() for x in ['sex', 'mar', 'age', 'marital_status_change']) and ':' not in col],
   'Socioeconomic': [col for col in decomposition_df.index if any(x in col.lower() for x in ['fincome', 'parentfstatus', 'employ']) and ':' not in col],
   'Loan Effects': [col for col in decomposition_df.index if 'quantile' in col.lower() and ':' not in col],
   'Controls': ['houseprice', 'houseprice_change', 'year', 'income_change_log'],
   'Interactions': [col for col in decomposition_df.index if ':' in col]
}

# Print results
print("\nDecomposition of Black-White Gap in Loan Outcomes")
print("=" * 80)
print(f"Total Gap: {total_gap:.4f}")
print("\nComponents by Variable Group:")

for group_name, variables in groups.items():
   print(f"\n{group_name}:")
   group_data = decomposition_df.loc[decomposition_df.index.isin(variables)]
   
   print("\nRaw Values:")
   print(group_data[['Endowments', 'Coefficients', 'Interaction']].round(4))
   
   print("\nPercentage of Total Gap:")
   print(group_data[['Endowments (%)', 'Coefficients (%)', 'Interaction (%)']].round(2))
   
   # Group subtotals
   subtotals = group_data.sum()
   print(f"\n{group_name} Subtotals:")
   print(f"Endowments: {subtotals['Endowments']:.4f} ({subtotals['Endowments (%)']:.2f}%)")
   print(f"Coefficients: {subtotals['Coefficients']:.4f} ({subtotals['Coefficients (%)']:.2f}%)")
   print(f"Interaction: {subtotals['Interaction']:.4f} ({subtotals['Interaction (%)']:.2f}%)")

# Overall totals
totals = decomposition_df.sum()
print("\nOverall Totals:")
print(f"Total Endowments: {totals['Endowments']:.4f} ({totals['Endowments (%)']:.2f}%)")
print(f"Total Coefficients: {totals['Coefficients']:.4f} ({totals['Coefficients (%)']:.2f}%)")
print(f"Total Interaction: {totals['Interaction']:.4f} ({totals['Interaction (%)']:.2f}%)")

# Save results
decomposition_df.to_csv("decomposition_results.csv")


# Belows are for paper formating purpose

# In[57]:


# Step 1: Extract model variables and filter dataset
# Get variable names from model formula
model_vars_set = set()
for var in model.model.exog_names:
    # Extract base variable name (remove categorical prefix/suffix)
    if 'C(' in var:
        base_var = var.split('C(')[1].split(')')[0].split('[')[0]
        model_vars_set.add(base_var)
    elif ':' in var:
        # For interactions, extract both variables
        parts = var.split(':')
        for part in parts:
            if 'C(' in part:
                base_var = part.split('C(')[1].split(')')[0].split('[')[0]
                model_vars_set.add(base_var)
            else:
                model_vars_set.add(part.strip())
    else:
        model_vars_set.add(var)

# Add the outcome variable
model_vars_set.add('OwnerChange')
model_vars_set.add('id')
model_vars_set.add('black')

# Filter main_df to keep only model variables
model_df = main_df[[col for col in model_vars_set if col in main_df.columns]].copy()

print(f"Model variables: {sorted(model_vars_set)}")
print(f"Number of variables in filtered dataset: {len(model_df.columns)}")
print(f"Dataset shape: {model_df.shape}")


# In[58]:


# Step 2: Generate descriptive statistics for all variables (using RAW, non-log-transformed numbers)
# Map log-transformed variables back to their original raw versions
# Use main_df since it has quantile_dummy; start from filtered_df_not_missing_black for raw values

# Important: Some variables in filtered_df_not_missing_black are LOG-TRANSFORMED, so we must back-transform them
raw_data_full = filtered_df_not_missing_black.copy()
raw_data_black = filtered_df_not_missing_black[filtered_df_not_missing_black['black'] == 1].copy()
raw_data_white = filtered_df_not_missing_black[filtered_df_not_missing_black['black'] == 0].copy()

# Also get quantile_dummy from main_df and merge back
quantile_data_full = main_df[['id', 'year', 'quantile_dummy']].copy()
quantile_data_full = quantile_data_full.drop_duplicates(subset=['id', 'year'])

# Back-transform log variables to get raw values
# fincome: log(fincome) needs to be exp'd
raw_data_full['fincome_raw'] = np.exp(raw_data_full['fincome'])
raw_data_black['fincome_raw'] = np.exp(raw_data_black['fincome'])
raw_data_white['fincome_raw'] = np.exp(raw_data_white['fincome'])

# houseprice: already raw (from HPI merge), no transformation needed
# But income_change is raw, not log'd

# houseprice_change: raw (no log transform)
# income_change_log: this is raw income_change, but we applied log for modeling. Here we show raw values

# Back-transform log(slamount) to get raw student loan amounts
# For zero values (no student loan), keep as 0; for others, exponentiate
raw_data_full['slamount_raw'] = np.where(raw_data_full['slamount'] == 0, 0, np.exp(raw_data_full['slamount']))
raw_data_black['slamount_raw'] = np.where(raw_data_black['slamount'] == 0, 0, np.exp(raw_data_black['slamount']))
raw_data_white['slamount_raw'] = np.where(raw_data_white['slamount'] == 0, 0, np.exp(raw_data_white['slamount']))

# wealth1change is raw (not log in the original data, only log_wealth1 is transformed)
# No back-transform needed for wealth1change

# Map variable names: 
var_mapping = {
    'fincome': 'fincome_raw',              # back-transformed from log (exp)
    'age': 'age',
    'houseprice': 'houseprice',            # raw values
    'houseprice_change': 'houseprice_change',  # raw values
    'year': 'year',
    'income_change_log': 'income_change',  # raw income change (not log in data, only log in model)
    'log_wealth1': 'wealth1',              # raw wealth1 (not log in data, only log in model)
    'wealth1change_log': 'wealth1change'   # raw wealth change (not log in data)
}

# For categorical, include quantile_dummy for student loan (from main_df)
categorical_vars = ['sex', 'grad', 'parentfstatus', 'mar', 'marital_status_change', 'employ']
quantile_var = 'quantile_dummy'

# Create summary statistics table
summary_stats = []

# For continuous variables - use RAW versions
for model_var, raw_var in var_mapping.items():
    if raw_var in raw_data_full.columns:
        full_mean = raw_data_full[raw_var].mean()
        full_std = raw_data_full[raw_var].std()
        full_n = raw_data_full[raw_var].notna().sum()
        
        black_mean = raw_data_black[raw_var].mean()
        black_std = raw_data_black[raw_var].std()
        black_n = raw_data_black[raw_var].notna().sum()
        
        white_mean = raw_data_white[raw_var].mean()
        white_std = raw_data_white[raw_var].std()
        white_n = raw_data_white[raw_var].notna().sum()
        
        summary_stats.append({
            'Variable': raw_var,  # Use raw variable name
            'Type': 'Continuous',
            'Full_Mean': full_mean,
            'Full_SD': full_std,
            'Full_N': full_n,
            'Black_Mean': black_mean,
            'Black_SD': black_std,
            'Black_N': black_n,
            'White_Mean': white_mean,
            'White_SD': white_std,
            'White_N': white_n
        })

# For categorical variables from filtered_df_not_missing_black
for var in categorical_vars:
    if var in raw_data_full.columns:
        unique_vals = raw_data_full[var].dropna().unique()
        if len(unique_vals) > 0:
            for val in sorted(unique_vals):
                full_pct = (raw_data_full[var] == val).mean() * 100
                black_pct = (raw_data_black[var] == val).mean() * 100
                white_pct = (raw_data_white[var] == val).mean() * 100
                
                var_label = f"{var}_{val}"
                
                summary_stats.append({
                    'Variable': var_label,
                    'Type': 'Categorical',
                    'Full_Pct': full_pct,
                    'Black_Pct': black_pct,
                    'White_Pct': white_pct
                })

# For quantile_dummy from main_df - use it as categorical showing % in each quartile
if quantile_var in main_df.columns:
    unique_quantiles = main_df[quantile_var].dropna().unique()
    if len(unique_quantiles) > 0:
        black_main = main_df[main_df['black'] == 1]
        white_main = main_df[main_df['black'] == 0]
        for val in sorted(unique_quantiles):
            full_pct = (main_df[quantile_var] == val).mean() * 100
            black_pct = (black_main[quantile_var] == val).mean() * 100
            white_pct = (white_main[quantile_var] == val).mean() * 100
            
            var_label = f"student_loan_Q{int(val)}"
            
            summary_stats.append({
                'Variable': var_label,
                'Type': 'Categorical',
                'Full_Pct': full_pct,
                'Black_Pct': black_pct,
                'White_Pct': white_pct
            })

# Create DataFrame
descriptive_stats_df = pd.DataFrame(summary_stats)

# Save to CSV
descriptive_stats_df.to_csv("descriptive_statistics.csv", index=False)
print("✅ Descriptive statistics saved to descriptive_statistics.csv")
print("   (All continuous variables in RAW form, not log-transformed)")
print("\n📋 Variable transformations in this table:")
print("   - fincome_raw: Back-transformed from log(fincome)")
print("   - houseprice, houseprice_change: RAW values")
print("   - income_change: RAW values (log version is only in model)")
print("   - wealth1, wealth1change: RAW values (log version is only in model)")
print("   - student_loan_Q1-Q4: Quantile bins (0=none/Q1/Q2/Q3/Q4) for student loans")
print(descriptive_stats_df.head(12))


# In[59]:


# Debug: Check quantile_dummy values
print("🔍 Checking quantile_dummy in raw_data_full:")
print(f"  - Column exists: {'quantile_dummy' in raw_data_full.columns}")
if 'quantile_dummy' in raw_data_full.columns:
    print(f"  - Unique values: {sorted(raw_data_full['quantile_dummy'].dropna().unique())}")
    print(f"  - Value counts:\n{raw_data_full['quantile_dummy'].value_counts().sort_index()}")


# In[60]:


# DIAGNOSTIC: Check student loan amount (slamount) variable
print("🔍 DIAGNOSTIC: Student Loan Amount (slamount) Analysis")
print("="*80)

# Check if slamount exists and basic stats
if 'slamount' in filtered_df_not_missing_black.columns:
    slamount_data = filtered_df_not_missing_black['slamount']
    print(f"\nBasic Statistics for slamount:")
    print(f"  - Count (non-null): {slamount_data.notna().sum()}")
    print(f"  - Data type: {slamount_data.dtype}")
    print(f"  - Min: {slamount_data.min()}")
    print(f"  - Max: {slamount_data.max()}")
    print(f"  - Mean: {slamount_data.mean():.2f}")
    print(f"  - Median: {slamount_data.median():.2f}")
    print(f"  - Std Dev: {slamount_data.std():.2f}")
    
    print(f"\nValue distribution:")
    print(f"  - Zeros: {(slamount_data == 0).sum()}")
    print(f"  - Positive values: {(slamount_data > 0).sum()}")
    print(f"  - NaN values: {slamount_data.isna().sum()}")
    
    print(f"\nTop 10 values:")
    print(slamount_data.nlargest(10).values)
    
    # By race breakdown
    print(f"\n📊 By Race:")
    print(f"  Black - Mean: {filtered_df_not_missing_black[filtered_df_not_missing_black['black']==1]['slamount'].mean():.2f}")
    print(f"  White - Mean: {filtered_df_not_missing_black[filtered_df_not_missing_black['black']==0]['slamount'].mean():.2f}")
else:
    print("⚠️ 'slamount' column not found in filtered_df_not_missing_black")
    print(f"Available columns: {filtered_df_not_missing_black.columns.tolist()}")


# In[61]:


# The issue: slamount in filtered_df_not_missing_black is LOG-TRANSFORMED
# We need to back-transform it: exp(log_value) = original_value

print("\n" + "="*80)
print("🔧 SOLUTION: Back-transform log(slamount) to get raw values")
print("="*80)

# Create raw slamount by exponentiating
filtered_df_not_missing_black['slamount_raw'] = np.exp(filtered_df_not_missing_black['slamount'])

# For rows where slamount == 0 (original zeros), set back to 0
filtered_df_not_missing_black.loc[filtered_df_not_missing_black['slamount'] == 0, 'slamount_raw'] = 0

print(f"\nRaw Student Loan Amount Statistics:")
print(f"  - Min: ${filtered_df_not_missing_black['slamount_raw'].min():,.2f}")
print(f"  - Max: ${filtered_df_not_missing_black['slamount_raw'].max():,.2f}")
print(f"  - Mean: ${filtered_df_not_missing_black['slamount_raw'].mean():,.2f}")
print(f"  - Median: ${filtered_df_not_missing_black['slamount_raw'].median():,.2f}")
print(f"  - Std Dev: ${filtered_df_not_missing_black['slamount_raw'].std():,.2f}")

print(f"\nZeros (no student loans): {(filtered_df_not_missing_black['slamount_raw'] == 0).sum()}")
print(f"Non-zero student loans: {(filtered_df_not_missing_black['slamount_raw'] > 0).sum()}")

print(f"\n📊 By Race (Raw Values):")
black_raw_mean = filtered_df_not_missing_black[filtered_df_not_missing_black['black']==1]['slamount_raw'].mean()
white_raw_mean = filtered_df_not_missing_black[filtered_df_not_missing_black['black']==0]['slamount_raw'].mean()
print(f"  Black - Mean: ${black_raw_mean:,.2f}")
print(f"  White - Mean: ${white_raw_mean:,.2f}")

print(f"\nTop 10 raw values:")
print(filtered_df_not_missing_black['slamount_raw'].nlargest(10).values)


# In[62]:


# Step 3: Export full model results with significance stars
# Function to add significance stars
def add_stars(p_value):
    if p_value < 0.01:
        return "***"
    elif p_value < 0.05:
        return "**"
    elif p_value < 0.1:
        return "*"
    else:
        return ""

# Get model results
coefficients = model.params
p_values = model.pvalues
variable_names = model.model.exog_names
cov_matrix = model.cov_params()
odds_ratios = np.exp(coefficients)
conf_int = model.conf_int()
odds_ratio_ci_lower = np.exp(conf_int[0])
odds_ratio_ci_upper = np.exp(conf_int[1])

# Create full model results table
full_model_results = pd.DataFrame({
    'Variable': variable_names,
    'Coefficient': coefficients.round(4),
    'P_Value': p_values.round(4),
    'Sig_Coef': [f"{coef:.4f}{add_stars(p)}" for coef, p in zip(coefficients, p_values)],
    'Odds_Ratio': odds_ratios.round(4),
    'OR_Lower_95CI': odds_ratio_ci_lower.round(4),
    'OR_Upper_95CI': odds_ratio_ci_upper.round(4),
    'Sig_OR': [f"{or_:.4f}{add_stars(p)}" for or_, p in zip(odds_ratios, p_values)]
})

# Save to CSV
full_model_results.to_csv("model_full_results.csv", index=False)
print("Full model results saved to model_full_results.csv")
print("\nFull Model Results (with significance):")
print(full_model_results[['Variable', 'Sig_Coef', 'Sig_OR']].to_string())


# In[63]:


# Step 4: Export race-stratified model results with significance stars
# Function to export race-stratified results
def export_race_model_results(model_obj, race_name):
    coefficients = model_obj.params
    p_values = model_obj.pvalues
    variable_names = model_obj.model.exog_names
    odds_ratios = np.exp(np.clip(coefficients, -700, 700))
    conf_int = model_obj.conf_int()
    odds_ratio_ci_lower = np.exp(np.clip(conf_int[0], -700, 700))
    odds_ratio_ci_upper = np.exp(np.clip(conf_int[1], -700, 700))
    
    race_results = pd.DataFrame({
        'Variable': variable_names,
        'Coefficient': coefficients.round(4),
        'P_Value': p_values.round(4),
        'Sig_Coef': [f"{coef:.4f}{add_stars(p)}" for coef, p in zip(coefficients, p_values)],
        'Odds_Ratio': odds_ratios.round(4),
        'OR_Lower_95CI': odds_ratio_ci_lower.round(4),
        'OR_Upper_95CI': odds_ratio_ci_upper.round(4),
        'Sig_OR': [f"{or_:.4f}{add_stars(p)}" for or_, p in zip(odds_ratios, p_values)]
    })
    
    filename = f"model_{race_name}_results.csv"
    race_results.to_csv(filename, index=False)
    print(f"\n{race_name} model results saved to {filename}")
    print(f"\n{race_name} Group - Model Results (with significance):")
    print(race_results[['Variable', 'Sig_Coef', 'Sig_OR']].to_string())
    
    return race_results

# Export Black and White model results
black_model_results = export_race_model_results(black_model, "Black")
white_model_results = export_race_model_results(white_model, "White")

# Create a comparison table
comparison_results = pd.DataFrame({
    'Variable': black_model_results['Variable'],
    'Black_Coef': black_model_results['Sig_Coef'],
    'Black_OR': black_model_results['Sig_OR'],
    'White_Coef': white_model_results['Sig_Coef'],
    'White_OR': white_model_results['Sig_OR']
})

comparison_results.to_csv("model_race_comparison.csv", index=False)
print("\nRace comparison table saved to model_race_comparison.csv")


# In[64]:


# Step 5: Export decomposition table with significance stars for raw numbers and percentages
# Add significance stars to decomposition table based on p-values
# We'll use t-tests to determine significance of decomposition components

from scipy import stats as sp_stats

# Get p-values for coefficients from both models to determine significance
black_coefs = black_model.params
white_coefs = white_model.params
black_pvalues = black_model.pvalues
white_pvalues = white_model.pvalues

# Create enriched decomposition table with significance indicators
decomposition_export = pd.DataFrame()

for idx, var in enumerate(decomposition_df.index):
    row = decomposition_df.loc[var]
    
    # Determine significance based on the variables involved
    # Check if the coefficient is significant in white model (preferred for decomposition)
    if var in white_pvalues.index:
        p_val = white_pvalues[var]
        sig_marker = add_stars(p_val)
    else:
        sig_marker = ""
    
    decomposition_export = pd.concat([decomposition_export, pd.DataFrame({
        'Variable': [var],
        'Endowments': [f"{row['Endowments']:.4f}{sig_marker}"],
        'Endowments_Pct': [f"{row['Endowments (%)']:.2f}%"],
        'Coefficients': [f"{row['Coefficients']:.4f}{sig_marker}"],
        'Coefficients_Pct': [f"{row['Coefficients (%)']:.2f}%"],
        'Interaction': [f"{row['Interaction']:.4f}{sig_marker}"],
        'Interaction_Pct': [f"{row['Interaction (%)']:.2f}%"],
    })], ignore_index=True)

# Add group subtotals
groups_dict = {
    'Demographics': [col for col in decomposition_df.index if any(x in col.lower() for x in ['sex', 'mar', 'age', 'marital_status_change']) and ':' not in col],
    'Socioeconomic': [col for col in decomposition_df.index if any(x in col.lower() for x in ['fincome', 'parentfstatus', 'employ']) and ':' not in col],
    'Loan Effects': [col for col in decomposition_df.index if 'quantile' in col.lower() and ':' not in col],
    'Controls': ['houseprice', 'houseprice_change', 'year', 'income_change_log', 'log_wealth1', 'wealth1change_log'],
    'Interactions': [col for col in decomposition_df.index if ':' in col]
}

group_summary_rows = []
for group_name, vars_list in groups_dict.items():
    group_data = decomposition_df.loc[decomposition_df.index.isin(vars_list)]
    if len(group_data) > 0:
        subtotals = group_data.sum()
        group_summary_rows.append({
            'Variable': f"[GROUP] {group_name}",
            'Endowments': f"{subtotals['Endowments']:.4f}",
            'Endowments_Pct': f"{subtotals['Endowments (%)']:.2f}%",
            'Coefficients': f"{subtotals['Coefficients']:.4f}",
            'Coefficients_Pct': f"{subtotals['Coefficients (%)']:.2f}%",
            'Interaction': f"{subtotals['Interaction']:.4f}",
            'Interaction_Pct': f"{subtotals['Interaction (%)']:.2f}%",
        })

# Add overall totals
overall_totals = decomposition_df.sum()
group_summary_rows.append({
    'Variable': "[TOTAL] All Components",
    'Endowments': f"{overall_totals['Endowments']:.4f}",
    'Endowments_Pct': f"{overall_totals['Endowments (%)']:.2f}%",
    'Coefficients': f"{overall_totals['Coefficients']:.4f}",
    'Coefficients_Pct': f"{overall_totals['Coefficients (%)']:.2f}%",
    'Interaction': f"{overall_totals['Interaction']:.4f}",
    'Interaction_Pct': f"{overall_totals['Interaction (%)']:.2f}%",
})

# Add group summary rows
decomposition_export = pd.concat([decomposition_export, pd.DataFrame(group_summary_rows)], ignore_index=True)

# Save to CSV
decomposition_export.to_csv("decomposition_results_export.csv", index=False)
print("\nDecomposition results with significance and group subtotals saved to decomposition_results_export.csv")
print("\nDecomposition Export Preview:")
print(decomposition_export.to_string())


# In[65]:


# Save final analytical dataset with only MODEL VARIABLES (including student loan amount)
print("Saving final analytical dataset (model variables only)...\n")

# First, merge quantile_dummy from main_df into filtered_df_not_missing_black
model_data = filtered_df_not_missing_black.copy()
quantile_vars = main_df[['id', 'year', 'quantile_dummy']].copy()
model_data = model_data.merge(quantile_vars, on=['id', 'year'], how='left', validate='m:1')

# Model variables based on the formula:
# OwnerChange ~ fincome + age + C(sex) + C(grad) + C(parentfstatus) + C(mar) + houseprice + 
# houseprice_change + year + C(marital_status_change) + income_change_log + C(employ) + 
# C(quantile_dummy) + wealth1change_log + log_wealth1 + C(quantile_dummy):C(grad)
# PLUS: slamount (student loan amount)

model_variables = [
    'id',  # Keep for identification
    'OwnerChange',  # Outcome
    'fincome',  # Log version
    'age',
    'sex',
    'grad',
    'parentfstatus',
    'mar',
    'houseprice',
    'houseprice_change',
    'year',
    'marital_status_change',
    'income_change_log',
    'employ',
    'quantile_dummy',
    'slamount',  # Student loan amount (log version)
    'wealth1change_log',
    'log_wealth1'
]

# Select only model variables
final_analytical_data_clean = model_data[model_variables].copy()

# Save to CSV
final_analytical_data_clean.to_csv('final_analytical_data.csv', index=False)

print(f"✅ Final analytical data saved: {final_analytical_data_clean.shape[0]:,} rows × {final_analytical_data_clean.shape[1]} columns")
print(f"File: final_analytical_data.csv")
print(f"\nVariables included ({len(model_variables)}):")
for i, var in enumerate(model_variables, 1):
    print(f"  {i:2d}. {var}")
print(f"\nOriginal dataset had {filtered_df_not_missing_black.shape[1]} columns")
print(f"Final dataset has {len(model_variables)} columns")

