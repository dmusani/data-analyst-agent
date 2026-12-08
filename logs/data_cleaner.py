def data_cleaner(data_raw):
    import pandas as pd
    import numpy as np
    
    # Step 1: Remove columns with more than 40% missing values
    data_cleaned = data_raw.loc[:, data_raw.isna().mean() <= 0.4]
    
    # Step 2: Standardize text in string columns
    for col in data_cleaned.select_dtypes(include=['object']).columns:
        # Strip leading/trailing whitespace and collapse repeated spaces
        data_cleaned[col] = data_cleaned[col].str.strip().str.replace(r'\s+', ' ', regex=True)
        
        # Convert to proper case for categorical columns (excluding ID-like columns)
        if col not in ['Transaction ID']:  # Assuming Transaction ID is ID-like
            data_cleaned[col] = data_cleaned[col].str.title()
    
    # Step 3: Handle outliers in numeric columns
    for col in data_cleaned.select_dtypes(include=[np.number]).columns:
        if col not in ['Transaction ID']:  # Skip ID-like columns
            Q1 = data_cleaned[col].quantile(0.25)
            Q3 = data_cleaned[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_fence = Q1 - 1.5 * IQR
            upper_fence = Q3 + 1.5 * IQR
            
            # Cap values outside the fences
            is_whole = data_cleaned[col].dropna().mod(1).eq(0).all()
            data_cleaned[col] = data_cleaned[col].clip(lower=lower_fence, upper=upper_fence)
            if is_whole:
                data_cleaned[col] = data_cleaned[col].round()
    
    # Step 4: Impute missing values
    for col in data_cleaned.columns:
        if data_cleaned[col].isna().any():
            if data_cleaned[col].dtype in [np.float64, np.int64]:
                # Numeric columns
                fill_value = data_cleaned[col].mean()
                if data_cleaned[col].dropna().mod(1).eq(0).all():
                    fill_value = round(fill_value)
                data_cleaned[col] = data_cleaned[col].fillna(fill_value)
            else:
                # Categorical columns
                fill_value = data_cleaned[col].mode()[0]
                data_cleaned[col] = data_cleaned[col].fillna(fill_value)
    
    # Step 5: Remove duplicate rows
    data_cleaned = data_cleaned.drop_duplicates()
    
    return data_cleaned