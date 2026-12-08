from setuptools import find_packages, setup

package_name = 'amr_calibration'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='fastatop',
    maintainer_email='safariamirparsa@gmail.com',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'data_collector = amr_calibration.data_collector:main',
            'motion_controller = amr_calibration.motion_controller:main',
            'scenario_manager = amr_calibration.scenario_manager:main',
            'calibration_solver = amr_calibration.calibration_solver:main',
        ],
    },
)
