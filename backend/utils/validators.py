"""Utility functions for input validation and mapping."""

import pandas as pd
import numpy as np
from typing import Union, Dict


def map_gender(value: Union[str, int]) -> int:
    """
    Map gender value to standardized integer.
    
    Args:
        value: Gender value as string ('male', 'nam', 'female', 'nữ')
            or numeric legacy coding (0, 1, 2)
    
    Returns:
        int: Model encoding (0=female, 1=male)
        
    Raises:
        ValueError: If value cannot be mapped
    """
    if isinstance(value, str):
        v = value.strip().lower()
        if v in {"male", "m", "nam", "man"}:
            return 1
        if v in {"female", "f", "nu", "nữ", "woman"}:
            return 0

        # Accept explicit 0/1 strings
        if v in {"0", "1"}:
            return int(v)

    # Numeric mapping (legacy dataset coding):
    # 0=female, 1=female (legacy), 2=male
    if value in {0, "0"}:
        return 0
    if value in {1, "1"}:
        return 0
    if value in {2, "2"}:
        return 1

    raise ValueError("gender phải là 0/1, 1/2 hoặc male/female")


def map_three_level(value: Union[str, int], field_name: str = "field") -> int:
    """
    Map three-level categorical value (normal, above normal, very high) to integer.
    
    Args:
        value: Value as string or int (1, 2, or 3)
        field_name: Name of field (for error messages)
    
    Returns:
        int: 1 (normal), 2 (above normal), or 3 (very high)
        
    Raises:
        ValueError: If value cannot be mapped
    """
    labels = {
        "normal": 1,
        "above normal": 2,
        "above_normal": 2,
        "high": 2,
        "well above normal": 3,
        "very high": 3,
        "severe": 3,
    }
    if isinstance(value, str):
        v = value.strip().lower()
        if v in labels:
            return labels[v]
    try:
        ivalue = int(value)
    except Exception as exc:
        raise ValueError(f"{field_name} phải là 1/2/3 hoặc nhãn mô tả") from exc
    if ivalue not in {1, 2, 3}:
        raise ValueError(f"{field_name} phải nằm trong {{1, 2, 3}}")
    return ivalue


def map_binary(value: Union[str, int, bool], field_name: str = "field") -> int:
    """
    Map binary value to 0 or 1.
    
    Args:
        value: Value as string, int, or bool
        field_name: Name of field (for error messages)
    
    Returns:
        int: 0 or 1
        
    Raises:
        ValueError: If value cannot be mapped
    """
    if isinstance(value, str):
        v = value.strip().lower()
        if v in {"1", "true", "yes", "y", "on", "co", "có", "yes"}:
            return 1
        if v in {"0", "false", "no", "n", "off", "khong", "không"}:
            return 0
    if isinstance(value, bool):
        return int(value)
    try:
        ivalue = int(value)
    except Exception as exc:
        raise ValueError(f"{field_name} phải là 0/1 hoặc true/false") from exc
    if ivalue not in {0, 1}:
        raise ValueError(f"{field_name} phải là 0 hoặc 1")
    return ivalue


def normalize_user_input(user_input: Union[Dict, pd.DataFrame, pd.Series], bmi = True, bp_ratio = False) -> pd.DataFrame:
    """
    Normalize and validate user input into a standardized DataFrame.
    
    Args:
        user_input: Raw user input (dict, DataFrame, or Series)
    
    Returns:
        pd.DataFrame: Normalized input as single-row DataFrame with all required fields
        
    Raises:
        ValueError: If validation fails
        TypeError: If input format is invalid
    """
    # Convert to dict
    if isinstance(user_input, pd.DataFrame):
        if len(user_input) != 1:
            raise ValueError("user_input DataFrame phải có đúng 1 dòng")
        user_input = user_input.iloc[0].to_dict()
    elif isinstance(user_input, pd.Series):
        user_input = user_input.to_dict()
    elif not isinstance(user_input, dict):
        raise TypeError("user_input phải là dict, Series, hoặc DataFrame 1 dòng")

    data = dict(user_input)

    # Check required fields
    required = [
        "age", "gender", "height", "weight", "systolic", "diastolic",
        "cholesterol", "glucose", "smoke", "alcohol", "physical_activity"
    ]
    missing = [c for c in required if c not in data]
    if missing:
        raise ValueError(f"Thiếu các trường đầu vào: {missing}")

    # Map and validate values
    data["age"] = float(data["age"])
    data["gender"] = map_gender(data["gender"])
    data["height"] = float(data["height"])
    data["weight"] = float(data["weight"])
    data["systolic"] = float(data["systolic"])
    data["diastolic"] = float(data["diastolic"])
    data["cholesterol"] = map_three_level(data["cholesterol"], "cholesterol")
    data["glucose"] = map_three_level(data["glucose"], "glucose")
    data["smoke"] = map_binary(data["smoke"], "smoke")
    data["alcohol"] = map_binary(data["alcohol"], "alcohol")
    data["physical_activity"] = map_binary(data["physical_activity"], "physical_activity")

    # Validate ranges
    if data["age"] <= 0:
        raise ValueError("age phải lớn hơn 0")
    if data["height"] <= 0:
        raise ValueError("height phải lớn hơn 0")
    if data["weight"] <= 0:
        raise ValueError("weight phải lớn hơn 0")
    if data["systolic"] <= data["diastolic"]:
        raise ValueError("systolic phải lớn hơn diastolic")

    # Calculate BMI
    if bmi:
        data["bmi"] = data["weight"] / ((data["height"] / 100.0) ** 2)

    if bp_ratio:
        data["bp_ratio"] = data["systolic"] / data["diastolic"]

    return pd.DataFrame([data])


def validate_prediction_input(model_input: pd.DataFrame, expected_columns: list) -> bool:
    """
    Validate that model input has all required columns.
    
    Args:
        model_input: Model input DataFrame
        expected_columns: List of expected column names
    
    Returns:
        bool: True if valid
        
    Raises:
        ValueError: If validation fails
    """
    missing_cols = set(expected_columns) - set(model_input.columns)
    if missing_cols:
        raise ValueError(f"Thiếu các cột: {missing_cols}")
    return True
