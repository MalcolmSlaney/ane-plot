from app import FLAGS, app, get_backend

FLAGS(["wsgi", "--query_log_file=/home/mslaney/Projects/acn-plot/acn_queries.log"])
get_backend()
