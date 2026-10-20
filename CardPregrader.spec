# -*- mode: python ; coding: utf-8 -*-
block_cipher = None
a = Analysis(['app.py'], pathex=['.'], binaries=[], datas=[], hiddenimports=[],
             hookspath=[], runtime_hooks=[],
             excludes=['tkinter', 'PySide6.QtWebEngineCore', 'PySide6.QtWebEngineWidgets', 'PySide6.QtQml', 'PySide6.QtQuick',
                       'PySide6.Qt3DCore', 'PySide6.QtMultimedia', 'PySide6.QtPdf', 'matplotlib', 'scipy', 'pandas', 'IPython'],
             noarchive=False)
pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name='Card Pregrader', debug=False, strip=False, upx=False,
          console=False, argv_emulation=False, target_arch='arm64', codesign_identity=None, entitlements_file=None)
coll = COLLECT(exe, a.binaries, a.zipfiles, a.datas, strip=False, upx=False, name='Card Pregrader')
app = BUNDLE(coll, name='Card Pregrader.app', icon='icon.icns', bundle_identifier='com.ryancarver.cardpregrader',
             info_plist={
                 'CFBundleShortVersionString': '1.2.0', 'CFBundleVersion': '1.2.0',
                 'NSHighResolutionCapable': True, 'LSMinimumSystemVersion': '12.0',
                 'NSDesktopFolderUsageDescription': 'Card Pregrader reads your card scans and saves results where you choose.',
                 'NSDocumentsFolderUsageDescription': 'Card Pregrader reads your card scans and saves results where you choose.',
                 'NSDownloadsFolderUsageDescription': 'Card Pregrader reads your card scans and saves results where you choose.',
                 'CFBundleDocumentTypes': [{'CFBundleTypeName': 'Card scan', 'CFBundleTypeRole': 'Viewer', 'LSHandlerRank': 'Alternate',
                                            'LSItemContentTypes': ['public.jpeg', 'public.png', 'public.tiff', 'public.folder']}],
             })
