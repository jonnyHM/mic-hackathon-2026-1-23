@echo off
REM Live mode: process every new image the microscope saves into a folder.
REM Edit the four values below, then double-click this file (after installing, see README Quickstart).
set REF=C:\SEM\test01\reference.tif
set FOLDER=C:\SEM\test01
set OUT=C:\SEM\test01\aidic_results
set PIXEL_UM=0.03722
call .venv\Scripts\activate.bat
aidic watch --ref "%REF%" --dir "%FOLDER%" --out "%OUT%" --pixel-size %PIXEL_UM% --crop-bottom 244
