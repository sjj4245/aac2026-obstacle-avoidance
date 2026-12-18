from glob import glob

from setuptools import find_packages, setup

package_name = 'obstacle_avoidance_node'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml', 'README.md']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='AAC2026',
    maintainer_email='aac2026@example.com',
    description='LiDAR-based static obstacle avoidance on an inside driving line',
    license='BSD-3-Clause',
    entry_points={'console_scripts': [
        'obstacle_avoidance_node = obstacle_avoidance_node.node:main',
    ]},
)
