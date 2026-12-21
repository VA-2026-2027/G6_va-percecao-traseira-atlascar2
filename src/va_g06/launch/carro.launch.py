"""
URDF COMUM do ATLASCAR2 (G6 + G7 + G04): um robot_state_publisher publica no /tf_static a
pose de todos os sensores no carro — câmara traseira (G6), LiDAR VLP-16 (G04), IMU e antena
GNSS (G7) — e o modelo 3D do carro para o RViz/Foxglove.

  ros2 launch va_g06 carro.launch.py

As poses da câmara e do Velodyne vêm do .env (CAM_X ... CAM_YAW, com CAM_Z = altura ao chão, e
VELO_X ... VELO_YAW). A TF dinâmica
map -> base_link é do ESKF 3D do G7 (serviço 'localizacao' do compose).
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.substitutions import Command
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

from va_g06.urdf_camara import POSE_LIDAR, POSE_OMISSAO


def generate_launch_description():
    share = get_package_share_directory('va_g06')
    args = ' '.join(f'cam_{a}:={os.environ.get(k, d)}' for a, k, d in POSE_OMISSAO)
    args += ' ' + ' '.join(f'velo_{a}:={os.environ.get(k) or d}' for a, k, d in POSE_LIDAR)
    urdf = os.path.join(share, 'urdf', 'atlascar2.urdf.xacro')
    descricao = ParameterValue(Command(f'xacro {urdf} {args}'), value_type=str)
    return LaunchDescription([
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             name='urdf_atlascar2', parameters=[{'robot_description': descricao}], output='screen'),
    ])
