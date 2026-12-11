"""
Perceção 3D traseira do grupo G04 (Velodyne VLP-16) no projeto conjunto:

  /velodyne_points -> segmentacao_solo -> /g04/{estrada, solo, obstaculos, nuvem_filtrada}
                                       -> classificacao_objetos -> /g04/classificacao (JSON)
                                                                   /g04/classificacao_markers

  ros2 launch lidar_traseiro lidar.launch.py [use_sim_time:=true]

Os nós são os do G04, sem alterações; os tópicos /percecao/* passam a /g04/* por remapeamento
(o /percecao/* genérico chocava com os outros grupos). A TF base_footprint -> velodyne vem do
URDF comum do carro (va_g06/urdf/atlascar2.urdf.xacro), com a pose medida pelo G04. A
reprodução de gravações é a do compose (perfil reproduzir).
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

TOPICOS = ('estrada', 'solo', 'obstaculos', 'nuvem_filtrada', 'classificacao', 'classificacao_markers')


def generate_launch_description():
    params = os.path.join(get_package_share_directory('lidar_traseiro'), 'config', 'params.yaml')
    sim = ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool)
    remap = [(f'/percecao/{t}', f'/g04/{t}') for t in TOPICOS]
    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        Node(package='lidar_traseiro', executable='segmentacao_solo_obst', name='segmentacao_solo',
             parameters=[params, {'use_sim_time': sim}], remappings=remap, output='screen'),
        Node(package='lidar_traseiro', executable='classificacao_objetos', name='classificacao_objetos',
             parameters=[params, {'use_sim_time': sim}], remappings=remap, output='screen'),
    ])
