"""eegbench serve: the dashboard answered by a service, which reads the records again on every page load.

security.py   the Host and Origin checks, and the header that carries the session credential
access.py     local mode's one-time link and session credential, and the order the checks run in
app.py        the routes: the page and the API it reads
transport.py  the 127.0.0.1 socket that hands admitted requests to the app
"""
