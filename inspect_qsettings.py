import sys
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QSettings

app = QApplication(sys.argv)

s = QSettings()
print("QSettings format:", s.format())
print("QSettings scope :", s.scope())
print("QSettings file  :", s.fileName())
keys = s.allKeys()
print("QSettings key count:", len(keys))
print("First keys:", keys[:50])
