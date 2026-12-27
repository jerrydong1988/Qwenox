"""Windows credential storage used by the already configured Copilot provider.

Only the provider-specific BYOK entry is accessed. No credential enumeration.
Rollback payloads use current-user DPAPI and never go into helper responses.
"""
import ctypes
from ctypes import wintypes as w
import os
import re


class CredentialError(Exception):
    pass


class Credential(ctypes.Structure):
    _fields_ = [('Flags', w.DWORD), ('Type', w.DWORD), ('TargetName', w.LPWSTR),
                ('Comment', w.LPWSTR), ('LastWritten', w.FILETIME),
                ('CredentialBlobSize', w.DWORD), ('CredentialBlob', ctypes.POINTER(w.BYTE)),
                ('Persist', w.DWORD), ('AttributeCount', w.DWORD),
                ('Attributes', ctypes.c_void_p), ('TargetAlias', w.LPWSTR), ('UserName', w.LPWSTR)]


class Blob(ctypes.Structure):
    _fields_ = [('size', w.DWORD), ('data', ctypes.POINTER(w.BYTE))]


def protect(data, decrypt=False):
    if os.name != 'nt':
        raise CredentialError('Windows credential protection is unavailable')
    source = (w.BYTE * len(data)).from_buffer_copy(data)
    incoming, outgoing = Blob(len(data), source), Blob()
    api = ctypes.WinDLL('crypt32', use_last_error=True)
    fn = api.CryptUnprotectData if decrypt else api.CryptProtectData
    if not fn(ctypes.byref(incoming), None, None, None, None, 1, ctypes.byref(outgoing)):
        raise CredentialError('Credential backup protection failed')
    kernel = ctypes.WinDLL('kernel32')
    kernel.LocalFree.argtypes = [ctypes.c_void_p]
    try:
        return ctypes.string_at(outgoing.data, outgoing.size)
    finally:
        kernel.LocalFree(outgoing.data)


class WindowsCredentials:
    @staticmethod
    def target(provider):
        if not re.fullmatch(r'[0-9a-fA-F-]{36}', provider):
            raise CredentialError('Unknown Copilot provider identity')
        return f'byok:{provider}:apiKey.github-copilot-app'

    def _read(self, provider):
        if os.name != 'nt':
            raise CredentialError('Windows credential storage is unavailable')
        target = self.target(provider)
        api = ctypes.WinDLL('advapi32', use_last_error=True)
        api.CredReadW.argtypes = [w.LPCWSTR, w.DWORD, w.DWORD, ctypes.POINTER(ctypes.POINTER(Credential))]
        api.CredFree.argtypes = [ctypes.c_void_p]
        ptr = ctypes.POINTER(Credential)()
        if not api.CredReadW(target, 1, 0, ctypes.byref(ptr)):
            if ctypes.get_last_error() == 1168:
                return None
            raise CredentialError('Cannot read Copilot credential')
        try:
            item = ptr.contents
            if item.AttributeCount:
                raise CredentialError('Unsupported Copilot credential attributes')
            raw = ctypes.string_at(item.CredentialBlob, item.CredentialBlobSize)
            encoding = 'utf-16-le' if b'\0' in raw else 'utf-8'
            return {'secret': raw.decode(encoding), 'encoding': encoding,
                    'persist': item.Persist, 'user': item.UserName, 'comment': item.Comment}
        finally:
            api.CredFree(ptr)

    def read(self, provider):
        record = self._read(provider)
        return None if record is None else record['secret']

    def write(self, provider, value):
        target = self.target(provider)
        api = ctypes.WinDLL('advapi32', use_last_error=True)
        if value is None:
            api.CredDeleteW.argtypes = [w.LPCWSTR, w.DWORD, w.DWORD]
            if not api.CredDeleteW(target, 1, 0) and ctypes.get_last_error() != 1168:
                raise CredentialError('Cannot restore absent Copilot credential')
            return
        old = self._read(provider)
        encoded = value.encode(old['encoding'] if old else 'utf-16-le')
        raw = (w.BYTE * len(encoded)).from_buffer_copy(encoded)
        item = Credential()
        item.Type, item.TargetName = 1, target
        item.UserName = old['user'] if old else f'byok:{provider}:apiKey'
        item.Comment = old['comment'] if old else None
        item.Persist = old['persist'] if old else 3
        item.CredentialBlobSize, item.CredentialBlob = len(encoded), raw
        api.CredWriteW.argtypes = [ctypes.POINTER(Credential), w.DWORD]
        if not api.CredWriteW(ctypes.byref(item), 0):
            raise CredentialError('Cannot write Copilot credential')


STORE = WindowsCredentials()
