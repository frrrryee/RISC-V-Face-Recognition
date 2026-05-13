import cv2
import os
import numpy as np
import time

# 数据集路径
DATASET_PATH = 'faces_dataset'
if not os.path.exists(DATASET_PATH):
    os.makedirs(DATASET_PATH)

# 采集人脸数据（支持正脸和侧脸）
class FaceCollector:
    def __init__(self, person_name, pose_type='frontal', num_samples_per_pose=50):
        self.person_name = person_name
        self.num_samples_per_pose = num_samples_per_pose
        self.pose_type = pose_type
        if pose_type == 'frontal':
            self.face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
            self.pose_name = '正脸'
            self.tip = '请正对摄像头，适当转头、抬头、低头'
        else:
            self.face_cascade = cv2.CascadeClassifier('haarcascade_profileface.xml')
            self.pose_name = '侧脸'
            self.tip = '请侧对摄像头，采集侧脸'
        self.save_path = os.path.join(DATASET_PATH, person_name)
        if not os.path.exists(self.save_path):
            os.makedirs(self.save_path)

    def augment_image(self, img):
        imgs = [img]
        imgs.append(cv2.flip(img, 1))  # 水平翻转
        for alpha in [0.8, 1.2]:
            imgs.append(cv2.convertScaleAbs(img, alpha=alpha, beta=0))
        return imgs

    def is_frontal(self, x, y, w, h, frame_shape):
        img_h, img_w = frame_shape[:2]
        cx, cy = x + w // 2, y + h // 2
        center_x, center_y = img_w // 2, img_h // 2
        ratio = w / h
        # 放宽条件
        return abs(cx - center_x) < img_w * 0.25 and abs(cy - center_y) < img_h * 0.25 and 0.7 < ratio < 1.3

    def collect(self):
        cap = cv2.VideoCapture(4)
        count = 0
        print(f'{self.tip}，采集{self.pose_name}（按q退出采集）')
        while True:
            ret, frame = cap.read()
            if not ret:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, 1.2, 4)
            side = 'frontal' if self.pose_type == 'frontal' else 'left'
            # 侧脸采集时尝试右侧
            if self.pose_type == 'profile' and len(faces) == 0:
                flipped = cv2.flip(gray, 1)
                faces = self.face_cascade.detectMultiScale(flipped, 1.2, 4)
                side = 'right'
            for (x, y, w, h) in faces:
                if self.pose_type == 'frontal':
                    if not self.is_frontal(x, y, w, h, frame.shape):
                        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 2)
                        continue
                if self.pose_type == 'profile' and side == 'right':
                    x = gray.shape[1] - x - w  # 翻转回原坐标
                face_img = gray[y:y+h, x:x+w]
                face_resized = cv2.resize(face_img, (200, 200))
                for idx, aug_img in enumerate(self.augment_image(face_resized)):
                    filename = f'{side}_{count}_{idx}.jpg'
                    save_dir = self.save_path  # 直接保存到用户名目录
                    if not os.path.exists(save_dir):
                        os.makedirs(save_dir)
                    cv2.imwrite(os.path.join(save_dir, filename), aug_img)
                count += 1
                print(f'{self.pose_name}({side}) 已采集: {count}')
                time.sleep(0.3)
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                if count >= self.num_samples_per_pose:
                    break
            cv2.putText(frame, self.tip, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.imshow('Collecting', frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or count >= self.num_samples_per_pose:
                break
        cap.release()
        cv2.destroyAllWindows()
        print(f'{self.pose_name}采集完成！')

# 训练人脸识别模型
class FaceTrainer:
    def __init__(self):
        self.model = cv2.face.LBPHFaceRecognizer_create()

    def train(self):
        faces = []
        labels = []
        label_map = {}
        label_id = 0
        for person_name in os.listdir(DATASET_PATH):
            person_path = os.path.join(DATASET_PATH, person_name)
            if not os.path.isdir(person_path):
                continue
            label_map[label_id] = person_name
            for img_name in os.listdir(person_path):
                img_path = os.path.join(person_path, img_name)
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue
                faces.append(img)
                labels.append(label_id)
            label_id += 1
        if not faces:
            print('没有找到人脸数据，请先采集数据。')
            return None
        self.model.train(faces, np.array(labels))
        self.model.save('face_model.yml')
        with open('label_map.txt', 'w', encoding='utf-8') as f:
            for k, v in label_map.items():
                f.write(f'{k}:{v}\n')
        print('训练完成，模型已保存。')

# 实时人脸识别
class FaceRecognizer:
    

    def recognize(self):
        cap = cv2.VideoCapture(4)
        print('开始实时人脸识别，按q退出。')
        while True:
            ret, frame = cap.read()
            if not ret:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            cv2.imshow('Face Recognition', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        cap.release()
        cv2.destroyAllWindows()

# 主程序入口
if __name__ == '__main__':
    while True:
        print('\n1. 采集正脸数据')
        print('2. 采集侧脸数据')
        print('3. 训练模型')
        print('4. 实时识别')
        print('0. 退出')
        choice = input('请选择操作(1/2/3/4/0): ')
        if choice == '1':
            name = input('请输入采集人名: ')
            collector = FaceCollector(name, pose_type='frontal')
            collector.collect()
        elif choice == '2':
            name = input('请输入采集人名: ')
            collector = FaceCollector(name, pose_type='profile')
            collector.collect()
        elif choice == '3':
            trainer = FaceTrainer()
            trainer.train()
        elif choice == '4':
            recognizer = FaceRecognizer()
            recognizer.recognize()
        elif choice == '0':
            print('已退出。')
            break
        else:
            print('无效选择，请重新输入。') 
