#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rclpy
import time
import cv2
import math
import numpy as np
import warnings  
from rclpy.node import Node
from sensor_msgs.msg import Image
from sensor_msgs.msg import LaserScan
from xycar_msgs.msg import XycarMotor
from rclpy.qos import qos_profile_sensor_data
from cv_bridge import CvBridge

# 다항식 피팅(np.polyfit) 시 데이터 부족으로 발생하는 RankWarning 경고문이 터미널에 출력되는 것을 차단
warnings.simplefilter('ignore', np.RankWarning)

class TrackDriverNode(Node):

    def __init__(self):
        super().__init__('driver')
        
        # ROS2 메시지와 OpenCV 이미지 간 변환을 위한 브릿지 객체 생성
        self.bridge = CvBridge()
        self.lidar_ranges = None
        self.prev_steering_angle = 0.0
        
        # 주행 성능 파라미터 초기화
        self.base_speed = 16.0  # 직선 구간 기준 기본 주행 속도
        self.target_lane = 1  # 1: 1차로 주행 모드 / 그 외: 2차로 주행 모드
        self.prev_error = 0.0   # PD 제어의 D(미분) 항 계산을 위한 직전 오차값
        self.front_image = None # 카메라 콜백을 통해 수신된 전방 원본 이미지 저장용
        
        # Xycar 모터 제어 명령을 발행할 퍼블리셔 등록
        self.motor_publisher = self.create_publisher(XycarMotor, 'xycar_motor', 1)
        self.motor_msg = XycarMotor()
        
        # 안전을 위해 노드 기동 시 차량을 우선 정지 상태로 설정 후 2초간 대기
        self.drive(angle=0.0, speed=0.0)
        time.sleep(2)
        
        self.get_logger().info(f'----- Xycar Extreme Cornering Node Started -----')
        
        # [구독 설정] 카메라 피드 및 라이다 스캔 데이터 토픽 구독 (Best Effort 프로파일 적용)
        self.sub_front = self.create_subscription(
            Image, '/usb_cam/image_raw/front', self.cam_callback_front, qos_profile_sensor_data)
        self.sub_lidar = self.create_subscription(
            LaserScan, '/scan', self.lidar_callback, qos_profile_sensor_data)
        
        # 유니티(Unity) 시뮬레이터 통신 주기 및 동기화 안정성을 고려한 0.05초(20Hz) 주기 타이머 설정
        self.timer = self.create_timer(0.05, self.process_autodrive)
              
    def cam_callback_front(self, data): 
        # 수신된 ROS2 이미지 메시지를 OpenCV에서 사용할 수 있는 BGR8 포맷으로 변환
        self.front_image = self.bridge.imgmsg_to_cv2(data, "bgr8")
        
    def lidar_callback(self, msg):      
        # 라이다 센서의 거리 데이터 배열을 클래스 변수에 저장
        self.lidar_ranges = msg.ranges   

    def drive(self, angle, speed):
        # 자이카 펌웨어 및 주행 모델 표준 규격에 맞추어 float 형식으로 메시지 발행
        self.motor_msg.angle = float(angle)
        self.motor_msg.speed = float(speed)
        self.motor_publisher.publish(self.motor_msg)

    def warp_image(self, img):
        # 3차원 도로 영상을 위에서 내려다보는 형태의 2차원 평면(Top-View)으로 변환하는 Bird's Eye View 함수
        h, w = img.shape[:2]
        
        # 원본 이미지에서 왜곡할 관심 영역의 네 꼭지점 (사다리꼴 형태)
        src = np.float32([
            [int(w * 0.02), h],           
            [int(w * 0.35), int(h * 0.55)], 
            [int(w * 0.65), int(h * 0.55)], 
            [int(w * 0.98), h]            
        ])
        # 변환 후 출력될 직사각형 형태의 네 꼭지점 좌표
        dst = np.float32([
            [int(w * 0.15), h],
            [int(w * 0.15), 0],
            [int(w * 0.85), 0],
            [int(w * 0.85), h]
        ])
        
        # 원근 변환 행렬 도출 및 이미지 워핑 적용
        M = cv2.getPerspectiveTransform(src, dst)
        return cv2.warpPerspective(img, M, (w, h), flags=cv2.INTER_LINEAR)

    def process_autodrive(self):
        cv2.waitKey(1) # OpenCV 실시간 윈도우 갱신 및 키 이벤트를 위한 대기 루틴
        
        if self.front_image is None:
            return
        
        # 원본 전방 이미지 복사 및 가로/세로, 화면 중심점 계산
        frame_front = self.front_image.copy()
        h, w = frame_front.shape[:2]
        screen_center = w // 2
        
        # [이미지 전처리] HSV 색상 공간 변환 및 가우시안 블러를 이용한 고주파 노이즈 제거
        hsv = cv2.cvtColor(frame_front, cv2.COLOR_BGR2HSV)
        hsv = cv2.GaussianBlur(hsv, (5, 5), 0)
        
        # 흰색 차선 이진화를 위한 채도(S) 및 명도(V) 임계값 마스킹
        lower_white = np.array([0, 0, 190])
        upper_white = np.array([180, 40, 255])
        mask_white = cv2.inRange(hsv, lower_white, upper_white)
        
        # 노란색 차선 이진화를 위한 색상(H), 채도(S), 명도(V) 임계값 마스킹
        lower_yellow = np.array([15, 80, 100])
        upper_yellow = np.array([35, 255, 255])
        mask_yellow = cv2.inRange(hsv, lower_yellow, upper_yellow)
        
        # 이진화 마스크 및 컬러 모니터링 화면을 버드아이뷰로 원근 변환
        warped_white = self.warp_image(mask_white)
        warped_yellow = self.warp_image(mask_yellow)
        warped_color = self.warp_image(frame_front)
        
        # [차선 선택 분기 로직] 지정된 타겟 차선에 맞추어 좌/우 영역별 추종할 색상 마스크 재배치
        if self.target_lane == 1:
            # 1차로 모드: 화면 좌측은 흰색 선(실선), 화면 우측은 노란색 선(점선) 추종
            combined_target_mask = np.zeros_like(warped_white)
            combined_target_mask[:, :screen_center] = warped_white[:, :screen_center]
            combined_target_mask[:, screen_center:] = warped_yellow[:, screen_center:]
        else:
            # 2차로 모드: 화면 좌측은 노란색 선(점선), 화면 우측은 흰색 선(실선) 추종
            combined_target_mask = np.zeros_like(warped_white)
            combined_target_mask[:, :screen_center] = warped_yellow[:, :screen_center]
            combined_target_mask[:, screen_center:] = warped_white[:, screen_center:]

        # 슬라이딩 윈도우의 시작점(초기 차선 위치)을 찾기 위해 화면 하단 절반(h//2:) 영역의 수직 히스토그램 생성
        hist_left = np.sum(combined_target_mask[h//2:, :screen_center], axis=0)
        hist_right = np.sum(combined_target_mask[h//2:, screen_center:], axis=0)
        
        steering_angle = 0.0
        current_speed = self.base_speed
        
        # 좌측 또는 우측 히스토그램에서 유효한 픽셀 강도의 최댓값이 임계값(10)을 넘는 경우 주행 제어 시작
        if np.max(hist_left) > 10 or np.max(hist_right) > 10:
            
            # [슬라이딩 윈도우 파라미터 세팅]
            nwindows = 5         # 화면을 세로로 분할할 윈도우 개수
            window_height = int(h / nwindows) # 단일 윈도우의 세로 픽셀 높이
            margin = 65          # 중심점 기준 좌우 검색 반경 (가로 너비의 절반)
            minpix = 15          # 재탐색(윈도우 중심 이동)을 유발하기 위한 최소 픽셀 개수 기준
            
            # 이진화 마스크 이미지에서 0이 아닌 유효 픽셀들의 X, Y 좌표 추출
            nonzero = combined_target_mask.nonzero()
            nonzeroy = np.array(nonzero[0])
            nonzerox = np.array(nonzero[1])
            
            # 히스토그램 최대 지점을 초기 윈도우 탐색 중심으로 세팅 (미검출 시 기본 마진 위치로 강제 대체)
            current_leftx = np.argmax(hist_left) if np.max(hist_left) > 10 else int(w * 0.2)
            current_rightx = np.argmax(hist_right) + screen_center if np.max(hist_right) > 10 else int(w * 0.8)
            
            left_lane_inds = []
            right_lane_inds = []
            
            # 하단에서부터 상단으로 슬라이딩 윈도우를 쌓아 올리며 차선 픽셀 인덱스 수집
            for window in range(nwindows):
                win_y_low = h - (window + 1) * window_height
                win_y_high = h - window * window_height
                
                # 좌/우 윈도우의 가로 경계면 설정
                win_xleft_low, win_xleft_high = current_leftx - margin, current_leftx + margin
                win_xright_low, win_xright_high = current_rightx - margin, current_rightx + margin
                
                # 모니터링용 영상에 윈도우 상자 시각화 (초록색 직사각형 사각형 그리 기)
                cv2.rectangle(warped_color, (win_xleft_low, win_y_low), (win_xleft_high, win_y_high), (0, 255, 0), 2)
                cv2.rectangle(warped_color, (win_xright_low, win_y_low), (win_xright_high, win_y_high), (0, 255, 0), 2)
                
                # 현재 설정된 윈도우 영역 내에 존재하는 유효 픽셀들의 인덱스 필터링
                good_left_inds = ((nonzeroy >= win_y_low) & (nonzeroy < win_y_high) & 
                                  (nonzerox >= win_xleft_low) & (nonzerox < win_xleft_high)).nonzero()[0]
                good_right_inds = ((nonzeroy >= win_y_low) & (nonzeroy < win_y_high) & 
                                   (nonzerox >= win_xright_low) & (nonzerox < win_xright_high)).nonzero()[0]
                
                left_lane_inds.append(good_left_inds)
                right_lane_inds.append(good_right_inds)
                
                # 탐색된 픽셀 수가 기준(minpix)을 초과하면 다음 윈도우 중심점을 해당 픽셀들의 평균 X 좌표로 이동
                if len(good_left_inds) > minpix: current_leftx = int(np.mean(nonzerox[good_left_inds]))
                if len(good_right_inds) > minpix: current_rightx = int(np.mean(nonzerox[good_right_inds]))
            
            # 수집된 각 윈도우별 인덱스 배열들을 하나로 병합
            left_lane_inds = np.concatenate(left_lane_inds)
            right_lane_inds = np.concatenate(right_lane_inds)

            # [조향 제어 타겟 지점 설정] 차량 전방으로부터 150픽셀 떨어진 Y축 라인 기준 조향 오차 도출
            target_y = h - 150 
            
            left_pos, right_pos = None, None
            
            # 수집된 좌측 차선 픽셀이 50개 초과 시, 2차 다항식(곡선)으로 피팅 후 target_y에서의 X 위치 산출
            if len(left_lane_inds) > 50:
                left_fit = np.polyfit(nonzeroy[left_lane_inds], nonzerox[left_lane_inds], 2)
                left_pos = left_fit[0]*target_y**2 + left_fit[1]*target_y + left_fit[2]
                
            # 수집된 우측 차선 픽셀이 50개 초과 시 동일하게 다항식 피팅 후 X 위치 산출
            if len(right_lane_inds) > 50:
                right_fit = np.polyfit(nonzeroy[right_lane_inds], nonzerox[right_lane_inds], 2)
                right_pos = right_fit[0]*target_y**2 + right_fit[1]*target_y + right_fit[2]
            
            # [목표 중앙점(target_center) 최종 확정 메커니즘]
            if left_pos is not None and right_pos is not None:
                # 양쪽 차선 모두 안정적으로 검출된 경우 그 정중앙을 타겟으로 설정
                target_center = (left_pos + right_pos) / 2.0
            elif left_pos is not None:
                # 좌측 차선만 보일 경우, 해당 차선 기준 우측으로 170픽셀 떨어진 위치를 가상 중앙으로 설정
                target_center = left_pos + 170
            elif right_pos is not None:
                # 우측 차선만 보일 경우, 해당 차선 기준 좌측으로 170픽셀 떨어진 위치를 가상 중앙으로 설정
                target_center = right_pos - 170
            else:
                target_center = screen_center
                
            # 현재 차량 중심(screen_center)과 목표 도로 중심(target_center) 간의 횡방향 오차 계산
            error = target_center - screen_center
            
            # [조향각 결정을 위한 PD 제어기 이득 설정]
            k_p = 0.95   # P(비례) 게인: 현재 오차에 민감하게 반응하여 조향각을 결정
            k_d = 0.4    # D(미분) 게인: 오차의 변화율을 감지하여 차량의 좌우 흔들림(오버슈트)을 감쇄
            
            error_diff = error - self.prev_error
            steering_angle = float((error * k_p) + (error_diff * k_d))
            self.prev_error = error # 다음 루프 미분 연산을 위해 현재 오차 누적 저장
            
            # =========================================================================
            # [업그레이드 2] 초급커브 돌파용 '가변 감속' 시스템
            # 핸들을 꺾는 각도(조향 크기)에 비례하여 속도를 선형적으로 감속 (최소 속도 비율 0.2 보장)
            reduction_factor = max(0.2, 1.0 - (abs(steering_angle) / 30.0)) 
            current_speed = self.base_speed * reduction_factor
            
            # 조향각 절댓값이 18도를 초과하는 헤어핀 코너 구간 주행 시, 관성 튕김 방지를 위해 시속 5 수준의 초저속 크루징 고정
            if abs(steering_angle) > 18.0:
                current_speed = 5
            # =========================================================================
                
            # 디버깅 및 시각화를 위해 목표 연산 지점에 파란색 원형 점 표시
            cv2.circle(warped_color, (int(target_center), target_y), 8, (255, 0, 0), -1)

        else:
            # [예외 처리 루틴 - 차선 미검출 예외 상황] 라이다 센서를 이용한 벽면 추종 백업 시스템 작동
            if self.lidar_ranges is not None and len(self.lidar_ranges) > 0:
                # 전방 좌측 사선(30도~60도 범위)의 유효한 라이다 거리 정보 필터링 (NaN, Inf 제외)
                valid_left = [self.lidar_ranges[i] for i in range(30, 60) 
                              if not math.isnan(self.lidar_ranges[i]) and not math.isinf(self.lidar_ranges[i])]
                # 전방 우측 사선(120도~150도 범위)의 유효한 라이다 거리 정보 필터링
                valid_right = [self.lidar_ranges[i] for i in range(120, 150) 
                               if not math.isnan(self.lidar_ranges[i]) and not math.isinf(self.lidar_ranges[i])]
                
                if len(valid_left) > 0 and len(valid_right) > 0:
                    # 양쪽 벽면 거리의 평균값을 내어 중앙으로부터의 편차 기반 라이다 P 제어 수행
                    left_wall_dist = np.mean(valid_left)
                    right_wall_dist = np.mean(valid_right)
                    lidar_error = left_wall_dist - right_wall_dist
                    k_p_lidar = 30.0  
                    steering_angle = float(lidar_error * k_p_lidar)
                    current_speed = self.base_speed * 0.6 # 벽면 주행 모드 진입 시 상시 안전 속도로 감속
                else:
                    # 라이다 데이터조차 불안정할 경우 직전 조향 명령 상태를 그대로 유지
                    steering_angle = self.prev_steering_angle
            else:
                steering_angle = self.prev_steering_angle

        # 자이카 조향 모터 보호 및 조향 제어 한계(-100 ~ 100) 값으로 하드웨어 클리핑 제한 적용
        steering_angle = max(-100.0, min(100.0, steering_angle))
        self.prev_steering_angle = steering_angle
        
        # 하드웨어 혹은 시뮬레이터 구동을 위한 모터 명령 최종 퍼블리시
        self.drive(angle=steering_angle, speed=current_speed)
        
        # [모니터링 디스플레이 합성] 주행 상태 파악을 위한 4분할 시각화 화면 구성 정의
        w_res, h_res = 320, 240
        f_view = cv2.resize(frame_front, (w_res, h_res))          # 원본 전방 시야 (좌측 상단)
        w_view = cv2.resize(warped_color, (w_res, h_res))         # 슬라이딩 윈도우 매핑 탑뷰 (우측 상단)
        m_view = cv2.resize(combined_target_mask, (w_res, h_res)) # 최종 이진화 마스크 영상 (하단 좌/우 배치용)
        m_view_color = cv2.cvtColor(m_view, cv2.COLOR_GRAY2BGR)
        
        # 4개의 개별 윈도우 채널을 하나의 대형 매트릭스로 병합 및 윈도우 출력
        top = np.hstack((f_view, w_view))
        bottom = np.hstack((m_view_color, m_view_color)) 
        combined_view = np.vstack((top, bottom))
        
        cv2.imshow("Lane-Selective Self Driving View", combined_view)

def main(args=None):
    rclpy.init(args=args)
    node = TrackDriverNode()
    try:
        rclpy.spin(node) # 노드가 인터럽트를 받기 전까지 무한 루프 구동 및 이벤트 처리
    except KeyboardInterrupt:
        pass
    finally:
        # 프로그램이 비정상 종료 혹은 강제 종료될 경우 차량을 즉시 안전하게 멈추고 자원 회수
        node.drive(angle=0.0, speed=0.0)
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()