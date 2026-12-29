from app import FLAGS, app, get_backend

FLAGS(["wsgi", 
       "--query_log_file=/home/mslaney/Projects/acn-plot/acn_queries.log", 
       "--cmudict_only_neighbors"])
get_backend()
