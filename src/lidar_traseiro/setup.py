from glob import glob

from setuptools import setup

package_name = 'lidar_traseiro'
setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', ['lidar_traseiro/params.yaml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Grupo 04',
    maintainer_email='alexandralage@ua.pt',
    description='Percecao 3D traseira com Velodyne VLP-16',
    license='MIT',
    entry_points={
        'console_scripts': [
            'segmentacao_solo_obst = lidar_traseiro.segmentacao_solo_obst:main',
            'classificacao_objetos = lidar_traseiro.classificacao_objetos:main',
        ],
    },
)
