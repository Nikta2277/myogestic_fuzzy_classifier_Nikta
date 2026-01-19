import sys
from PySide6.QtCore import QCoreApplication, QSettings
from PySide6.QtWidgets import QApplication

QCoreApplication.setOrganizationName("MyoGestic")
QCoreApplication.setApplicationName("MyoGestic")

app = QApplication(sys.argv)

s = QSettings()
print("Org :", QCoreApplication.organizationName())
print("App :", QCoreApplication.applicationName())
print("QSettings file:", s.fileName())
print("Key count:", len(s.allKeys()))
print("First keys:", s.allKeys()[:50])
