from glob import glob

from setuptools import find_packages, setup

package_name = 'sway_sim'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.py')),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
        ('share/' + package_name + '/urdf', glob('urdf/*.xacro')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Eric Christopher Böhmert',
    maintainer_email='105908065+ebohm22@users.noreply.github.com',
    description='Panda pick-and-place simulation, motion server and scripted baseline for Sway.',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'motion_server = sway_sim.motion_server:main',
            'run_episodes = sway_sim.episode_runner:main',
            'sim_tool = sway_sim.sim_tool:main',
            'camera_check = sway_sim.camera_check:main',
            'watchdog_check = sway_sim.watchdog_check:main',
        ],
    },
)
