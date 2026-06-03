from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'navegacion'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        # ↓ estas dos líneas nuevas
        (os.path.join('share', package_name, 'launch'), glob(os.path.join('launch', '*launch.[pxy][yma]*'))),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='draxfluss',
    maintainer_email='draxfluss@todo.todo',
    description='Estimación de estado con IMU',
    license='MIT',
    entry_points={
        'console_scripts': [
            'nav_node = navegacion.nav_node:main',
            'ekf_node = navegacion.ekf_node:main',
            'monitor = navegacion.monitor:main',
            'wheels = navegacion.wheels:main',
        ],
    },
)