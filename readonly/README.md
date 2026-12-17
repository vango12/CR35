# CR35-35/2.2C read-only probe

This is an independent probe for the CR35-35/2.2C six-axis collaborative robot. It does not modify the official xCoreSDK-CPP source tree or its examples.

The program only connects and reads SDK version, robot information, power state, operation mode, operation state, joint position, joint velocity, joint torque, and flange pose. It does not power on the robot, switch modes, start motion, send realtime commands, or write controller settings.

## Build

```powershell
$cmake = "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
& $cmake -S . -B build -G "Visual Studio 17 2022" -A x64 `
  -DXCORE_ROOT="D:/code/CR35/xCoreSDK-CPP"
& $cmake --build build --config Release
```

## Run when the robot is available

```powershell
.\build\bin\Release\cr35_readonly.exe 192.168.0.160
```

The optional second argument is the local IP used for realtime traffic. With no robot connected, the expected result is a connection failure. A successful compilation is the only validation possible without hardware.
