import sqlite3
import os
from datetime import datetime

# 病人信息数据库文件路径
PATIENT_DATABASE = 'patients.db'

def init_patient_db():
    """初始化病人信息数据库，创建病人信息表"""
    conn = sqlite3.connect(PATIENT_DATABASE)
    cursor = conn.cursor()
    
    # 创建病人信息表
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS patients (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id TEXT NOT NULL,
            patient_name TEXT NOT NULL,
            phone TEXT NOT NULL,
            gender TEXT NOT NULL,
            age INTEGER NOT NULL,
            indicator_value REAL,
            date TEXT NOT NULL,
            doctor_id INTEGER NOT NULL,
            description TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(patient_id, date)
        )
    ''')
    
    conn.commit()
    conn.close()

def add_patient_info(patient_id, patient_name, phone, gender, age, indicator_value, date, doctor_id, description):
    """添加病人信息到数据库"""
    conn = sqlite3.connect(PATIENT_DATABASE)
    cursor = conn.cursor()
    
    try:
        cursor.execute('''
            INSERT OR REPLACE INTO patients (patient_id, patient_name, phone, gender, age, indicator_value, date, doctor_id, description)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (patient_id, patient_name, phone, gender, age, indicator_value, date, doctor_id, description))
        
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        # 该病人在指定日期的信息已存在
        return False
    except Exception as e:
        print(f"添加病人信息时出错: {e}")
        return False
    finally:
        conn.close()

def get_all_patients():
    """获取所有病人信息"""
    conn = sqlite3.connect(PATIENT_DATABASE)
    cursor = conn.cursor()
    
    try:
        cursor.execute('SELECT * FROM patients ORDER BY created_at DESC')
        patients = cursor.fetchall()
        # 获取列名
        column_names = [description[0] for description in cursor.description]
        # 将结果转换为字典列表
        patients_dict_list = [dict(zip(column_names, patient)) for patient in patients]
        return patients_dict_list
    except Exception as e:
        print(f"获取病人信息时出错: {e}")
        return []
    finally:
        conn.close()

def get_patient_by_id(patient_id):
    """根据病人ID获取病人信息"""
    conn = sqlite3.connect(PATIENT_DATABASE)
    cursor = conn.cursor()
    
    try:
        cursor.execute('SELECT * FROM patients WHERE patient_id = ? ORDER BY date DESC', (patient_id,))
        patients = cursor.fetchall()
        # 获取列名
        column_names = [description[0] for description in cursor.description]
        # 将结果转换为字典列表
        patients_dict_list = [dict(zip(column_names, patient)) for patient in patients]
        return patients_dict_list
    except Exception as e:
        print(f"获取病人信息时出错: {e}")
        return []
    finally:
        conn.close()

if __name__ == '__main__':
    # 初始化数据库
    init_patient_db()
    print("病人信息数据库初始化完成")