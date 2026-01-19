import sys
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QSettings, QCoreApplication

from myogestic.gui.myogestic import MyoGestic

app = QApplication(sys.argv)

# construct window (don't need to show it)
w = MyoGestic()

print("Org :", QCoreApplication.organizationName())
print("App :", QCoreApplication.applicationName())

s = QSettings()
print("QSettings file :", s.fileName())
print("Key count:", len(s.allKeys()))
print("First keys:", s.allKeys()[:80])
