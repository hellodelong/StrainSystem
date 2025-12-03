# -*- coding: utf-8 -*-
import glob

from flask import Flask, render_template, request, redirect, url_for, flash, session, jsonify
import sqlite3
import hashlib
import os
import traceback
import sys
from functools import wraps
from werkzeug.utils import secure_filename
import torch
import cv2
import numpy as np
import base64
import time
from load_model import load_trained_model

# 导入轮播图相关模块
from init_carousel_db import get_carousel_items

app = Flask(__name__)
app.secret_key = 'your-secret-key-change-in-production'

# 确保上传目录存在
UPLOAD_FOLDER = 'static/uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# 数据库文件路径
DATABASE = 'users.db'
PATIENT_DATABASE = 'patients.db'

# 全局模型变量
model = None

def init_model():
    """初始化模型"""
    global model
    try:
        # 模型检查点路径
        checkpoint_path = 'logs\ResNet34_TSemGCNPredictor_a_20_40_setting13_Latests_camus_4ch_strain_SGD\checkpoint_best.pth.tar'
        
        # 加载模型
        print("正在加载模型...")
        model = load_trained_model(checkpoint_path=checkpoint_path)
        print("模型加载成功!")
    except Exception as e:
        print(f"模型加载失败: {e}")
        traceback.print_exc()
        model = None

def preprocess_images(image_paths):
    """预处理图像"""
    images = []
    for img_path in image_paths:
        try:
            # 读取图像
            image = cv2.imread(img_path)
            if image is None:
                print(f"无法读取图像: {img_path}")
                continue
                
            # 调整图像大小
            image = cv2.resize(image, (224, 224))
            
            # 转换颜色空间 BGR to RGB
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # 调整维度顺序 (H, W, C) -> (C, H, W)
            image = np.transpose(image, (2, 0, 1))
            images.append(image)
        except Exception as e:
            print(f"处理图像时出错 {img_path}: {e}")
            traceback.print_exc()
    
    if len(images) == 0:
        return None
    
    # 如果图像数量不足10张，重复最后一张图像
    while len(images) < 10:
        images.append(images[-1])
    
    # 如果图像数量超过10张，只取前10张
    if len(images) > 10:
        images = images[:10]
    
    # 转换为张量并添加批次维度
    return images

def distance_between_two_points(point1, point2):
    """ 
    计算两点之间的距离 
    :param point1: 第一个点的坐标，格式为 (x1, y1) 
    :param point2: 第二个点的坐标，格式为 (x2, y2) 
    :return: 两点之间的距离 
    """
    x1, y1 = point1 
    x2, y2 = point2 
    return np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)

def convert_image_to_base64(image):
    """将OpenCV图像转换为Base64编码"""
    try:
        # 将OpenCV图像编码为PNG格式
        success, buffer = cv2.imencode('.png', image)
        if not success:
            raise Exception("图像编码失败")
        
        # 将编码后的图像转换为Base64字符串
        img_base64 = base64.b64encode(buffer).decode('utf-8')
        
        # 返回完整的Data URL
        return f"data:image/png;base64,{img_base64}"
    except Exception as e:
        print(f"图像转换为Base64时出错: {e}")
        traceback.print_exc()
        return None

def distance_between_two_points(point1, point2):
    """
    计算两点之间的距离
    :param point1: 第一个点的坐标，格式为 (x1, y1)
    :param point2: 第二个点的坐标，格式为 (x2, y2)
    :return: 两点之间的距离
    """
    x1, y1 = point1
    x2, y2 = point2
    return np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)


def generate_base64_results(images, keypoints_pred):
    """生成Base64编码的可视化结果（不保存到磁盘）"""
    try:
        # 保存每帧图像和关键点
        base64_images = []
        keypoints_data = []  # 初始化关键点数据列表
        myocardium_lengths = []  # 初始化心肌长度列表
        
        T = images.shape[0]  # 时间序列长度
        for idx in range(T):
            image = images[idx]
            
            # 转换图像格式 (C, H, W) -> (H, W, C)
            image = np.transpose(image, (1, 2, 0))
            
            # 转换颜色空间 RGB to BGR
            image = cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_RGB2BGR)
            
            # 绘制预测关键点
            if idx < len(keypoints_pred):
                kps = keypoints_pred[idx]
                # 将关键点坐标重塑为 (N, 2) 格式
                kps = kps.reshape(-1, 2)
                
                # 计算心肌中心线长度（使用第25到48个点）
                myocardium_length = 0.0
                if len(kps) >= 48:
                    # 只使用第25到48个点（索引24到47）
                    selected_points = kps[24:48]
                    for i in range(len(selected_points) - 1):
                        myocardium_length += distance_between_two_points(selected_points[i], selected_points[i + 1])
                
                # 保存心肌长度数据（转换为Python原生float类型以避免JSON序列化问题）
                myocardium_lengths.append(float(myocardium_length))
                
                # 保存关键点数据
                keypoints_data.append({
                    'frame': idx,
                    'keypoints': kps.tolist(),
                    'myocardium_length': myocardium_length  # 添加心肌长度数据
                })
                
                # 在图像上绘制关键点，使用三种不同颜色和美化效果
                for i, pt in enumerate(kps):
                    x, y = int(pt[0]), int(pt[1])
                    # 确保点在图像范围内
                    if 0 <= x < image.shape[1] and 0 <= y < image.shape[0]:
                        # 根据点的索引选择颜色：
                        # 前24个点 (0-23): 红色
                        # 中间24个点 (24-47): 绿色
                        # 最后24个点 (48-71): 蓝色
                        if i < 24:
                            color = (0, 0, 255)  # BGR格式 - 红色
                        elif i < 48:
                            color = (0, 255, 0)  # BGR格式 - 绿色
                        else:
                            color = (255, 0, 0)  # BGR格式 - 蓝色
                        
                        # 美化关键点显示效果
                        # 1. 先绘制较大的白色边框
                        cv2.circle(image, (x, y), 4, (255, 255, 255), -1)  # 白色边框
                        # 2. 再绘制稍小的主要颜色点
                        cv2.circle(image, (x, y), 3, color, -1)  # 主要颜色点
                        # 3. 最后绘制中心高亮小点
                        cv2.circle(image, (x, y), 1, (255, 255, 255), -1)  # 白色中心高亮
            
            # 转换图像为Base64编码
            base64_img = convert_image_to_base64(image)
            if base64_img:
                base64_images.append(base64_img)
        
        return base64_images, keypoints_data
    except Exception as e:
        print(f"生成Base64可视化结果时出错: {e}")
        return [], []

def get_db_connection():
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    """初始化用户数据库"""
    with get_db_connection() as conn:
        conn.execute('''
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                phone TEXT UNIQUE NOT NULL,
                password TEXT NOT NULL,
                role TEXT DEFAULT 'user',
                avatar TEXT,
                name TEXT,
                workplace TEXT,
                position TEXT,
                department TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        conn.commit()

def hash_password(password):
    """哈希密码"""
    return hashlib.sha256(password.encode()).hexdigest()

def verify_password(password, hashed):
    """验证密码"""
    return hash_password(password) == hashed

def get_user_by_username(username):
    """根据用户名获取用户"""
    with get_db_connection() as conn:
        user = conn.execute('SELECT * FROM users WHERE username = ?', (username,)).fetchone()
        return user

def get_user_by_phone(phone):
    """根据手机号获取用户"""
    with get_db_connection() as conn:
        user = conn.execute('SELECT * FROM users WHERE phone = ?', (phone,)).fetchone()
        return user

def get_all_users():
    """获取所有用户"""
    with get_db_connection() as conn:
        users = conn.execute('SELECT id, username, phone, role, avatar, name, workplace, position, department, created_at FROM users ORDER BY id').fetchall()
        return [dict(user) for user in users]

def get_user_by_id(user_id):
    """根据ID获取用户"""
    with get_db_connection() as conn:
        user = conn.execute('SELECT * FROM users WHERE id = ?', (user_id,)).fetchone()
        return user

def update_user(user_id, username, phone, role, name=None, workplace=None, position=None, department=None, avatar=None):
    """更新用户信息"""
    with get_db_connection() as conn:
        if avatar:
            conn.execute('''
                UPDATE users 
                SET username = ?, phone = ?, role = ?, name = ?, workplace = ?, position = ?, department = ?, avatar = ?
                WHERE id = ?
            ''', (username, phone, role, name, workplace, position, department, avatar, user_id))
        else:
            conn.execute('''
                UPDATE users 
                SET username = ?, phone = ?, role = ?, name = ?, workplace = ?, position = ?, department = ?
                WHERE id = ?
            ''', (username, phone, role, name, workplace, position, department, user_id))
        conn.commit()

def delete_user(user_id):
    """删除用户"""
    with get_db_connection() as conn:
        conn.execute('DELETE FROM users WHERE id = ?', (user_id,))
        conn.commit()

def login_required(f):
    """登录装饰器"""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

def admin_required(f):
    """管理员权限装饰器"""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            return redirect(url_for('login'))
        user = get_user_by_id(session['user_id'])
        if not user or user['role'] != 'admin':
            flash('需要管理员权限')
            return redirect(url_for('index'))
        return f(*args, **kwargs)
    return decorated_function

@app.route('/')
def index():
    """主页"""
    if 'user_id' in session:
        user = get_user_by_id(session['user_id'])
        if user:
            # 获取所有病人信息用于显示在主页
            from patient_db import get_all_patients
            patients = get_all_patients()
            # 获取轮播图数据
            carousel_items = get_carousel_items()
            # 同时传递name变量以便在模板中显示
            return render_template('index.html', user=user, patients=patients, name=user['name'], carousel_items=carousel_items)
    return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    """登录"""
    if request.method == 'POST':
        phone = request.form['phone']
        password = request.form['password']
        login_type = request.form.get('login_type', 'user')  # 获取登录类型，默认为普通用户
        
        user = get_user_by_phone(phone)
        if user and verify_password(password, user['password']):
            # 检查登录类型是否匹配用户角色
            if login_type == 'admin' and user['role'] != 'admin':
                flash('此账户不是管理员账户')
            elif login_type == 'user' and user['role'] == 'admin':
                flash('管理员账户请使用管理员登录')
            else:
                session['user_id'] = user['id']
                session['role'] = user['role']
                return redirect(url_for('index'))
        else:
            flash('手机号或密码错误')
    
    return render_template('login.html')

@app.route('/logout')
def logout():
    """登出"""
    session.clear()
    return redirect(url_for('login'))

@app.route('/register', methods=['GET', 'POST'])
def register():
    """注册"""
    if request.method == 'POST':
        username = request.form['username']
        phone = request.form['phone']
        password = request.form['password']
        confirm_password = request.form['confirm_password']
        name = request.form.get('name', '')
        workplace = request.form.get('workplace', '')
        position = request.form.get('position', '')
        department = request.form.get('department', '')
        
        # 验证密码
        if password != confirm_password:
            flash('两次输入的密码不一致')
            return render_template('register.html')
        
        if len(password) < 6:
            flash('密码长度至少为6位')
            return render_template('register.html')
        
        # 检查用户名和手机号是否已存在
        if get_user_by_username(username):
            flash('用户名已存在')
            return render_template('register.html')
        
        if get_user_by_phone(phone):
            flash('手机号已存在')
            return render_template('register.html')
        
        # 处理头像上传
        avatar_data = None
        if 'avatar' in request.files:
            avatar = request.files['avatar']
            if avatar and avatar.filename != '':
                # 读取文件并转换为base64
                import base64
                from io import BytesIO
                buffer = BytesIO()
                avatar.save(buffer)
                buffer.seek(0)
                # 转换为base64
                avatar_data = base64.b64encode(buffer.getvalue()).decode('utf-8')
        
        # 创建用户
        try:
            with get_db_connection() as conn:
                conn.execute('''
                    INSERT INTO users (username, phone, password, avatar, role, name, workplace, position, department)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (username, phone, hash_password(password), avatar_data, 'user', name, workplace, position, department))
                conn.commit()
            
            flash('注册成功，请登录')
            return redirect(url_for('login'))
        except Exception as e:
            flash(f'注册失败: {str(e)}')
    
    return render_template('register.html')

@app.route('/profile', methods=['GET', 'POST'])
@login_required
def profile():
    """个人资料"""
    user = get_user_by_id(session['user_id'])
    
    if request.method == 'POST':
        # 获取表单数据
        name = request.form.get('name', user['name'])
        phone = request.form.get('phone', user['phone'])
        workplace = request.form.get('workplace', user['workplace'])
        position = request.form.get('position', user['position'])
        department = request.form.get('department', user['department'])
        
        # 处理头像上传
        avatar_data = user['avatar']  # 默认保持原头像
        if 'avatar' in request.files:
            file = request.files['avatar']
            if file and file.filename != '':
                # 读取文件并转换为base64
                import base64
                from io import BytesIO
                buffer = BytesIO()
                # 尝试保存文件到缓冲区
                file.save(buffer)
                buffer.seek(0)
                # 转换为base64
                avatar_data = base64.b64encode(buffer.getvalue()).decode('utf-8')
        
        # 更新密码（如果提供了新密码）
        new_password = request.form.get('new_password', '')
        if new_password:
            # 如果提供了新密码，则更新密码
            conn = sqlite3.connect(DATABASE)
            cursor = conn.cursor()
            cursor.execute('''
                UPDATE users 
                SET name=?, workplace=?, position=?, department=?, avatar=?, password=? 
                WHERE id=?
            ''', (name, workplace, position, department, avatar_data, hash_password(new_password), user['id']))
            conn.commit()
            conn.close()
        else:
            # 只更新其他信息
            conn = sqlite3.connect(DATABASE)
            cursor = conn.cursor()
            cursor.execute('''
                UPDATE users 
                SET name=?, workplace=?, position=?, department=?, avatar=? 
                WHERE id=?
            ''', (name, workplace, position, department, avatar_data, user['id']))
            conn.commit()
            conn.close()
        
        flash('个人信息更新成功！')
        return redirect(url_for('profile'))
    
    return render_template('profile.html', user=user)

# 心脏应变分析页面路由
@app.route('/strain-analysis')
@login_required
def strain_analysis():
    return render_template('upload.html')

# 文件上传路由
@app.route('/upload', methods=['GET', 'POST'])
@login_required
def upload_file():
    if request.method == 'POST':
        # 检查是否有文件被上传
        if 'files' not in request.files:
            flash('没有选择文件')
            return redirect(request.url)
        
        files = request.files.getlist('files')
        
        # 检查文件列表是否为空
        if len(files) == 0 or (len(files) == 1 and files[0].filename == ''):
            flash('没有选择文件')
            return redirect(request.url)
        
        # 限制最多上传10个文件
        if len(files) > 10:
            flash('最多只能上传10个文件')
            return redirect(request.url)
        
        saved_files = []
        # 保存所有文件
        for file in files:
            if file and file.filename != '':
                filename = file.filename
                file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(file_path)
                saved_files.append(filename)
        
        if saved_files:
            # 使用第一个文件作为分析文件
            return redirect(url_for('analyze_file', filename=saved_files[0]))
        else:
            flash('文件上传失败')
            return redirect(request.url)
    
    return render_template('upload.html')

@app.route('/analyze/<filename>')
@login_required
def analyze_file(filename):
    global model
    
    # 检查模型是否已加载
    if model is None:
        flash('模型未加载，请联系管理员')
        return redirect(url_for('upload_file'))
    
    # 获取上传文件路径
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    
    # 检查文件是否存在
    if not os.path.exists(file_path):
        flash('文件不存在')
        return redirect(url_for('upload_file'))
    
    try:
        # 记录开始时间
        start_time = time.time()
        
        # 获取所有上传的图像文件（假设是同一组图像）
        upload_dir = app.config['UPLOAD_FOLDER']
        image_extensions = ['*.jpg', '*.jpeg', '*.png']
        image_paths = []
        
        # 查找所有图像文件
        for extension in image_extensions:
            image_paths.extend(glob.glob(os.path.join(upload_dir, extension)))
        
        # 如果没有找到其他图像，则使用当前文件
        if not image_paths:
            image_paths = [file_path]
            
        # 预处理图像
        print(f"预处理 {len(image_paths)} 张图像...")
        images_tensor = preprocess_images(image_paths)
        
        if images_tensor is None:
            flash('图像预处理失败')
            return redirect(url_for('upload_file'))
        
        # 转换为张量并添加批次维度
        images_tensor = torch.tensor(np.array(images_tensor), dtype=torch.float32).unsqueeze(0)
        
        # 模型推理
        print("正在进行模型推理...")
        with torch.no_grad():
            outputs = model(images_tensor)
            
        # 获取预测关键点
        if isinstance(outputs, dict) and 'pred' in outputs:
            keypoints_pred = outputs['pred'].cpu().numpy()
        else:
            keypoints_pred = outputs.cpu().numpy() if hasattr(outputs, 'cpu') else np.array(outputs)
        
        # 记录结束时间
        end_time = time.time()
        processing_time = end_time - start_time
        
        # 生成Base64编码的可视化结果（不保存到磁盘）
        print("正在生成Base64编码的可视化结果...")
        base64_images, keypoints_data = generate_base64_results(
            images_tensor.squeeze(0).cpu().numpy(), 
            keypoints_pred[0]  # 取第一个样本的预测结果
        )
        
        if not base64_images:
            flash('可视化结果生成失败')
            return redirect(url_for('upload_file'))
        
        # 计算每张图像的关键点数量
        keypoint_count = 0
        if keypoints_data and len(keypoints_data) > 0:
            # 获取第一帧的关键点数量（假设每帧关键点数量相同）
            keypoint_count = len(keypoints_data[0]['keypoints'])
        
        # 提取心肌长度数据（确保转换为Python原生float类型以避免JSON序列化问题）
        myocardium_lengths = [float(frame_data['myocardium_length']) for frame_data in keypoints_data]
        
        # 计算应变值：(当前帧长度 - ED帧长度) / ED帧长度 * 100%
        strain_values = []
        if myocardium_lengths:
            ed_length = myocardium_lengths[0]  # 第0帧为ED帧
            for length in myocardium_lengths:
                strain = ((length - ed_length) / ed_length * 100) if ed_length != 0 else 0
                strain_values.append(float(strain))
        
        # 准备传递给模板的数据
        result_data = {
            'filename': filename,
            'image_count': len(base64_images),
            'keypoint_count': keypoint_count,  # 添加关键点数量
            'processing_time': round(processing_time, 2),
            'result_images': base64_images,  # 直接使用Base64编码的图像
            'keypoints_data': keypoints_data,  # 添加实际的关键点数据
            'myocardium_lengths': myocardium_lengths,  # 添加心肌长度数据
            'strain_values': strain_values  # 添加应变值数据
        }
        
        # 渲染结果页面
        return render_template('results.html', result=result_data)
        
    except Exception as e:
        print(f"分析过程中出错: {e}")
        traceback.print_exc()
        flash(f'分析失败: {str(e)}')
        return redirect(url_for('upload_file'))

@app.route('/api/current-user')
@login_required
def current_user_api():
    """获取当前用户信息的API"""
    user = get_user_by_id(session['user_id'])
    if user:
        return jsonify({
            'id': user['id'],
            'username': user['username'],
            'phone': user['phone'],
            'role': user['role'],
            'avatar': user['avatar']
        })
    return jsonify({'error': 'User not found'}), 404

# 管理员功能
@app.route('/user-management')
@admin_required
def user_management():
    """用户管理页面"""
    users = get_all_users()
    return render_template('user_management.html', users=users)

@app.route('/edit-user/<int:user_id>', methods=['GET', 'POST'])
@admin_required
def edit_user(user_id):
    """编辑用户"""
    user = get_user_by_id(user_id)
    if not user:
        flash('用户不存在')
        return redirect(url_for('user_management'))
    
    if request.method == 'POST':
        username = request.form['username']
        phone = request.form['phone']
        role = request.form['role']
        name = request.form['name']
        workplace = request.form['workplace']
        position = request.form['position']
        department = request.form['department']
        
        # 检查用户名和手机号是否与其他用户冲突
        existing_user = get_user_by_username(username)
        if existing_user and existing_user['id'] != user_id:
            flash('用户名已存在')
            return render_template('edit_user.html', user=user)
        
        existing_user = get_user_by_phone(phone)
        if existing_user and existing_user['id'] != user_id:
            flash('手机号已存在')
            return render_template('edit_user.html', user=user)
        
        # 处理头像上传
        avatar_filename = user['avatar']  # 保持原有头像
        if 'avatar' in request.files:
            avatar = request.files['avatar']
            if avatar and avatar.filename != '':
                filename = secure_filename(avatar.filename)
                if filename:
                    # 删除旧头像
                    if user['avatar']:
                        old_avatar_path = os.path.join(app.config['UPLOAD_FOLDER'], user['avatar'])
                        if os.path.exists(old_avatar_path):
                            os.remove(old_avatar_path)
                    
                    # 保存新头像
                    name, ext = os.path.splitext(filename)
                    avatar_filename = f"{name}_{hashlib.md5(phone.encode()).hexdigest()[:8]}{ext}"
                    avatar_path = os.path.join(app.config['UPLOAD_FOLDER'], avatar_filename)
                    avatar.save(avatar_path)
        
        # 更新用户信息
        update_user(user_id, username, phone, role, name, workplace, position, department, avatar_filename)
        flash('用户信息更新成功')
        return redirect(url_for('user_management'))
    
    return render_template('edit_user.html', user=user)

@app.route('/delete-user/<int:user_id>', methods=['POST'])
@admin_required
def delete_user_route(user_id):
    """删除用户"""
    user = get_user_by_id(user_id)
    if user:
        # 删除用户头像文件
        if user['avatar']:
            avatar_path = os.path.join(app.config['UPLOAD_FOLDER'], user['avatar'])
            if os.path.exists(avatar_path):
                os.remove(avatar_path)
        
        # 从数据库删除用户
        delete_user(user_id)
        flash('用户删除成功')
    else:
        flash('用户不存在')
    
    return redirect(url_for('user_management'))

@app.route('/admin-register', methods=['GET', 'POST'])
@admin_required
def admin_register():
    """管理员注册页面"""
    if request.method == 'POST':
        username = request.form['username']
        phone = request.form['phone']
        password = request.form['password']
        confirm_password = request.form['confirm_password']
        role = request.form['role']  # 获取角色字段
        name = request.form['name']
        workplace = request.form['workplace']
        position = request.form['position']
        department = request.form['department']
        
        # 验证密码
        if password != confirm_password:
            flash('两次输入的密码不一致')
            return render_template('admin_register.html')
        
        if len(password) < 6:
            flash('密码长度至少为6位')
            return render_template('admin_register.html')
        
        # 检查用户名和手机号是否已存在
        if get_user_by_username(username):
            flash('用户名已存在')
            return render_template('admin_register.html')
        
        if get_user_by_phone(phone):
            flash('手机号已存在')
            return render_template('admin_register.html')
        
        # 处理头像上传
        avatar_data = None
        if 'avatar' in request.files:
            avatar = request.files['avatar']
            if avatar and avatar.filename != '':
                # 读取文件并转换为base64
                import base64
                from io import BytesIO
                buffer = BytesIO()
                avatar.save(buffer)
                buffer.seek(0)
                # 转换为base64
                avatar_data = base64.b64encode(buffer.getvalue()).decode('utf-8')
        
        # 创建用户（包含角色和其他字段）
        try:
            with get_db_connection() as conn:
                conn.execute('''
                    INSERT INTO users (username, phone, password, avatar, role, name, workplace, position, department)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (username, phone, hash_password(password), avatar_data, role, name, workplace, position, department))
                conn.commit()
            
            flash('用户创建成功')
            return redirect(url_for('user_management'))
        except Exception as e:
            flash(f'用户创建失败: {str(e)}')
    
    return render_template('admin_register.html')

@app.route('/patient-info')
@login_required
def patient_info():
    """显示病人信息填写页面"""
    return render_template('patient_info.html')

@app.route('/save-patient-info', methods=['POST'])
@login_required
def save_patient_info():
    try:
        # 获取POST数据
        data = request.get_json()
        
        # 从session获取当前用户ID
        user_id = session.get('user_id')
        
        # 获取用户信息
        user = get_user_by_id(user_id)
        if not user:
            return jsonify({'success': False, 'message': '用户信息无效'})
        
        user_id = user['id']
        
        # 提取病人信息
        patient_id = data.get('patientId')
        patient_name = data.get('patientName')
        phone = data.get('phone')
        gender = data.get('gender')
        age = int(data.get('age', 0))
        indicator_value = float(data.get('indicatorValue', 0.0))
        date = data.get('date')
        doctor_id = int(data.get('doctorId', user_id))  # 默认使用当前用户ID作为医生ID
        description = data.get('description', '')
        
        # 连接病人信息数据库并保存数据
        conn = sqlite3.connect(PATIENT_DATABASE)
        cursor = conn.cursor()
        
        try:
            cursor.execute('''
                INSERT OR REPLACE INTO patients (patient_id, patient_name, phone, gender, age, indicator_value, date, doctor_id, description)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (patient_id, patient_name, phone, gender, age, indicator_value, date, doctor_id, description))
            
            conn.commit()
            return jsonify({'success': True, 'message': '病人信息保存成功'})
        except sqlite3.IntegrityError:
            return jsonify({'success': False, 'message': '该病人在指定日期的信息已存在'})
        except Exception as e:
            print(f"保存病人信息时出错: {e}")
            traceback.print_exc()
            return jsonify({'success': False, 'message': f'保存失败: {str(e)}'})
        finally:
            conn.close()
            
    except Exception as e:
        print(f"保存病人信息时出错: {e}")
        traceback.print_exc()
        return jsonify({'success': False, 'message': f'保存失败: {str(e)}'})

@app.route('/patient-detail/<patient_id>')
@login_required
def patient_detail(patient_id):
    """显示病人详情页面"""
    # 导入获取病人信息的函数
    from patient_db import get_patient_by_id
    
    # 获取病人信息
    patients = get_patient_by_id(patient_id)
    
    if not patients:
        flash('未找到该病人的信息')
        return redirect(url_for('index'))
    
    # 获取病人的基本信息（使用最新的记录）
    patient_basic_info = patients[0]
    
    return render_template('patient_detail.html', 
                         patient_basic_info=patient_basic_info, 
                         patient_records=patients)

# 轮播图管理路由
@app.route('/carousel-management')
@admin_required
def carousel_management():
    """轮播图管理页面"""
    # 获取所有轮播图项目
    from init_carousel_db import get_carousel_items
    carousel_items = get_carousel_items()
    return render_template('carousel_management.html', carousel_items=carousel_items)

@app.route('/add-carousel-item', methods=['POST'])
@admin_required
def add_carousel_item():
    """添加轮播图项目"""
    from init_carousel_db import add_carousel_item
    import os
    from werkzeug.utils import secure_filename
    
    # 标题和描述不再是必需的，使用默认值
    title = request.form.get('title', '轮播图')
    description = request.form.get('description', '')
    image_url = request.form.get('image_url')
    link_url = request.form.get('link_url')
    sort_order = request.form.get('sort_order', 0, type=int)
    
    # 处理文件上传
    if 'image_file' in request.files and request.files['image_file'].filename != '':
        image_file = request.files['image_file']
        if image_file:
            # 确保static/images/carousel目录存在
            carousel_dir = os.path.join('static', 'images', 'carousel')
            os.makedirs(carousel_dir, exist_ok=True)
            
            # 生成安全的文件名
            filename = secure_filename(image_file.filename)
            if filename != '':
                # 添加时间戳避免文件名冲突
                import time
                name, ext = os.path.splitext(filename)
                filename = f"{name}_{int(time.time())}{ext}"
                
                # 保存文件
                filepath = os.path.join(carousel_dir, filename)
                image_file.save(filepath)
                
                # 设置图片URL为相对路径
                image_url = f"/{filepath.replace(os.sep, '/')}"
    
    # 确保至少有图片URL
    if not image_url:
        flash('请提供图片URL或上传图片文件')
        return redirect(url_for('carousel_management'))
    
    item_id = add_carousel_item(title, description, image_url, link_url, sort_order)
    
    if item_id:
        flash('轮播图项目添加成功')
    else:
        flash('轮播图项目添加失败')
    
    return redirect(url_for('carousel_management'))

@app.route('/update-carousel-item/<int:item_id>', methods=['POST'])
@admin_required
def update_carousel_item(item_id):
    """更新轮播图项目"""
    from init_carousel_db import update_carousel_item, get_carousel_item_by_id
    import os
    from werkzeug.utils import secure_filename
    
    # 标题和描述不再是必需的，使用默认值
    title = request.form.get('title', '轮播图')
    description = request.form.get('description', '')
    image_url = request.form.get('image_url')
    link_url = request.form.get('link_url')
    sort_order = request.form.get('sort_order', 0, type=int)
    
    # 如果提供了新的图片URL，则使用新的图片URL
    # 否则保留原有的图片URL
    if not image_url:
        # 获取当前轮播图项目的信息
        current_item = get_carousel_item_by_id(item_id)
        if current_item:
            image_url = current_item['image_url']
    
    # 处理文件上传
    if 'image_file' in request.files and request.files['image_file'].filename != '':
        image_file = request.files['image_file']
        if image_file:
            # 确保static/images/carousel目录存在
            carousel_dir = os.path.join('static', 'images', 'carousel')
            os.makedirs(carousel_dir, exist_ok=True)
            
            # 生成安全的文件名
            filename = secure_filename(image_file.filename)
            if filename != '':
                # 添加时间戳避免文件名冲突
                import time
                name, ext = os.path.splitext(filename)
                filename = f"{name}_{int(time.time())}{ext}"
                
                # 保存文件
                filepath = os.path.join(carousel_dir, filename)
                image_file.save(filepath)
                
                # 设置图片URL为相对路径
                image_url = f"/{filepath.replace(os.sep, '/')}"
    
    # 确保至少有图片URL
    if not image_url:
        flash('请提供图片URL或上传图片文件')
        return redirect(url_for('carousel_management'))
    
    success = update_carousel_item(item_id, title, description, image_url, link_url, sort_order)
    
    if success:
        flash('轮播图项目更新成功')
    else:
        flash('轮播图项目更新失败')
    
    return redirect(url_for('carousel_management'))

@app.route('/delete-carousel-item/<int:item_id>', methods=['POST'])
@admin_required
def delete_carousel_item(item_id):
    """删除轮播图项目"""
    from init_carousel_db import delete_carousel_item
    
    success = delete_carousel_item(item_id)
    
    if success:
        flash('轮播图项目删除成功')
    else:
        flash('轮播图项目删除失败')
    
    return redirect(url_for('carousel_management'))

@app.route('/toggle-carousel-item-status/<int:item_id>', methods=['POST'])
@admin_required
def toggle_carousel_item_status(item_id):
    """切换轮播图项目状态"""
    from init_carousel_db import toggle_carousel_item_status
    
    success = toggle_carousel_item_status(item_id)
    
    if success:
        flash('轮播图项目状态更新成功')
    else:
        flash('轮播图项目状态更新失败')
    
    return redirect(url_for('carousel_management'))

@app.route('/api/carousel-item/<int:item_id>')
@admin_required
def api_get_carousel_item(item_id):
    """API获取单个轮播图项目详情"""
    from init_carousel_db import CAROUSEL_DATABASE
    import sqlite3
    
    try:
        conn = sqlite3.connect(CAROUSEL_DATABASE)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT id, title, description, image_url, link_url, sort_order, is_active
            FROM carousel_items 
            WHERE id = ?
        ''', (item_id,))
        
        item = cursor.fetchone()
        conn.close()
        
        if item:
            return jsonify(dict(item))
        else:
            return jsonify({'error': '轮播图项目不存在'}), 404
    except Exception as e:
        print(f"获取轮播图项目时出错: {e}")
        return jsonify({'error': '获取轮播图项目失败'}), 500

# 影像上传路由
@app.route('/image-upload')
@login_required
def image_upload():
    """影像信息填写页面"""
    return render_template('image_upload.html')

@app.route('/image-management')
@login_required
def image_management():
    """影像管理页面"""
    from image_db import init_image_db, get_images_by_user_id
    # 初始化影像数据库
    init_image_db()
    
    # 获取当前用户的所有影像信息
    user_id = session['user_id']
    images = get_images_by_user_id(user_id)
    
    # 获取当前用户信息
    user = get_user_by_id(user_id)
    
    return render_template('image_management.html', images=images, user=user)

@app.route('/delete-patient/<patient_id>', methods=['POST'])
@admin_required
def delete_patient_images(patient_id):
    """删除指定患者的所有影像（仅管理员可操作）"""
    try:
        from image_db import delete_images_by_patient_id
        
        # 删除该患者的所有影像
        deleted_count = delete_images_by_patient_id(patient_id)
        
        if deleted_count > 0:
            flash(f'成功删除患者 {patient_id} 的 {deleted_count} 张影像')
        else:
            flash(f'未找到患者 {patient_id} 的影像')
            
        return redirect(url_for('image_management'))
    except Exception as e:
        print(f"删除影像时出错: {e}")
        flash(f'删除失败: {str(e)}')
        return redirect(url_for('image_management'))

@app.route('/analyze-patient/<patient_id>')
@login_required
def analyze_patient(patient_id):
    """根据患者ID分析影像"""
    global model
    
    # 检查模型是否已加载
    if model is None:
        flash('模型未加载，请联系管理员')
        return redirect(url_for('image_management'))
    
    try:
        # 从数据库获取该患者的所有影像
        from image_db import get_images_by_patient_id
        patient_images = get_images_by_patient_id(patient_id)
        
        if not patient_images:
            flash('未找到该患者的影像文件')
            return redirect(url_for('image_management'))
        
        # 获取影像文件路径
        image_paths = [os.path.join(app.root_path, image['image_path'].lstrip('/')) for image in patient_images if image['image_path']]
        
        # 检查文件是否存在
        existing_image_paths = [path for path in image_paths if os.path.exists(path)]
        if not existing_image_paths:
            flash('影像文件不存在')
            return redirect(url_for('image_management'))
        
        # 记录开始时间
        start_time = time.time()
        
        # 预处理图像
        print(f"预处理 {len(existing_image_paths)} 张图像...")
        images_tensor = preprocess_images(existing_image_paths)
        
        if images_tensor is None:
            flash('图像预处理失败')
            return redirect(url_for('image_management'))
        
        # 转换为张量并添加批次维度
        images_tensor = torch.tensor(np.array(images_tensor), dtype=torch.float32).unsqueeze(0)
        
        # 模型推理
        print("正在进行模型推理...")
        with torch.no_grad():
            outputs = model(images_tensor)
            
        # 获取预测关键点
        if isinstance(outputs, dict) and 'pred' in outputs:
            keypoints_pred = outputs['pred'].cpu().numpy()
        else:
            keypoints_pred = outputs.cpu().numpy() if hasattr(outputs, 'cpu') else np.array(outputs)
        
        # 记录结束时间
        end_time = time.time()
        processing_time = end_time - start_time
        
        # 生成Base64编码的可视化结果（不保存到磁盘）
        print("正在生成Base64编码的可视化结果...")
        base64_images, keypoints_data = generate_base64_results(
            images_tensor.squeeze(0).cpu().numpy(), 
            keypoints_pred[0]  # 取第一个样本的预测结果
        )
        
        if not base64_images:
            flash('可视化结果生成失败')
            return redirect(url_for('image_management'))
        
        # 计算每张图像的关键点数量
        keypoint_count = 0
        if keypoints_data and len(keypoints_data) > 0:
            # 获取第一帧的关键点数量（假设每帧关键点数量相同）
            keypoint_count = len(keypoints_data[0]['keypoints'])
        
        # 提取心肌长度数据（确保转换为Python原生float类型以避免JSON序列化问题）
        myocardium_lengths = [float(frame_data['myocardium_length']) for frame_data in keypoints_data]
        
        # 计算应变值：(当前帧长度 - ED帧长度) / ED帧长度 * 100%
        strain_values = []
        if myocardium_lengths:
            ed_length = myocardium_lengths[0]  # 第0帧为ED帧
            for length in myocardium_lengths:
                strain = ((length - ed_length) / ed_length * 100) if ed_length != 0 else 0
                strain_values.append(float(strain))
        
        # 准备传递给模板的数据
        result_data = {
            'filename': patient_id,  # 使用patient_id作为标识
            'image_count': len(base64_images),
            'keypoint_count': keypoint_count,  # 添加关键点数量
            'processing_time': round(processing_time, 2),
            'result_images': base64_images,  # 直接使用Base64编码的图像
            'keypoints_data': keypoints_data,  # 添加实际的关键点数据
            'myocardium_lengths': myocardium_lengths,  # 添加心肌长度数据
            'strain_values': strain_values  # 添加应变值数据
        }
        
        # 渲染结果页面
        return render_template('results.html', result=result_data)
        
    except Exception as e:
        print(f"分析过程中出错: {e}")
        traceback.print_exc()
        flash(f'分析失败: {str(e)}')
        return redirect(url_for('image_management'))

@app.route('/save-image-info', methods=['POST'])
@login_required
def save_image_info():
    """保存影像信息并处理文件上传"""
    from image_db import init_image_db, add_image_info
    from werkzeug.utils import secure_filename
    import os
    import time
    import uuid
    
    # 初始化影像数据库
    init_image_db()
    
    # 获取表单数据
    patient_id = request.form.get('patient_id')
    dep = request.form.get('dep')
    hospital = request.form.get('hospital')
    
    # 检查必填字段
    if not patient_id:
        flash('患者编号不能为空')
        return redirect(url_for('image_upload'))
    
    # 处理文件上传
    uploaded_files = []
    if 'image_files' in request.files:
        files = request.files.getlist('image_files')
        
        # 限制最多上传10个文件
        if len(files) > 10:
            flash('最多只能上传10个文件')
            return redirect(url_for('image_upload'))
        
        # 为这次上传创建唯一的子文件夹
        timestamp = int(time.time())
        unique_id = str(uuid.uuid4())[:8]
        subfolder_name = f"{patient_id}_{timestamp}_{unique_id}"
        uploads_dir = os.path.join('static', 'images', 'uploads', subfolder_name)
        os.makedirs(uploads_dir, exist_ok=True)
        
        # 保存所有文件
        for file in files:
            if file and file.filename != '':
                # 生成安全的文件名
                filename = secure_filename(file.filename)
                if filename != '':
                    # 添加时间戳避免文件名冲突
                    name, ext = os.path.splitext(filename)
                    filename = f"{name}_{int(time.time())}{ext}"
                    
                    # 保存文件到子文件夹
                    filepath = os.path.join(uploads_dir, filename)
                    file.save(filepath)
                    
                    # 设置图片路径为相对路径
                    image_path = f"/{filepath.replace(os.sep, '/')}"
                    uploaded_files.append(image_path)
    
    # 检查文件是否上传成功
    if not uploaded_files:
        flash('请选择影像文件')
        return redirect(url_for('image_upload'))
    
    # 保存每个影像信息到数据库
    user_id = session['user_id']
    saved_count = 0
    failed_count = 0
    
    for image_path in uploaded_files:
        image_id = add_image_info(user_id, patient_id, dep, hospital, image_path)
        if image_id:
            saved_count += 1
        else:
            failed_count += 1
    
    if saved_count > 0 and failed_count == 0:
        flash(f'成功上传并保存 {saved_count} 个影像文件')
        return redirect(url_for('image_upload'))
    elif saved_count > 0 and failed_count > 0:
        flash(f'部分上传成功: {saved_count} 个文件保存成功, {failed_count} 个文件保存失败')
        return redirect(url_for('image_upload'))
    else:
        flash('影像信息保存失败')
        return redirect(url_for('image_upload'))

if __name__ == '__main__':
    try:
        # 初始化数据库
        init_db()
        
        # 初始化轮播图数据库
        try:
            from init_carousel_db import init_carousel_db
            init_carousel_db()
            print("轮播图数据库初始化成功")
        except Exception as e:
            print(f"轮播图数据库初始化失败: {e}")
            # 即使轮播图数据库初始化失败，也要继续启动应用
            pass
        
        # 初始化模型
        init_model()
        
        # 启动Flask应用
        print("正在启动Flask应用...")
        app.run(debug=True, host='0.0.0.0', port=5003, use_reloader=False)
    except Exception as e:
        print(f"启动应用时发生错误: {e}")
        traceback.print_exc()
        sys.exit(1)