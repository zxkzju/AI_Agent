import streamlit as st
from psycopg_pool import ConnectionPool
from psycopg.rows import dict_row

DB_URI = "postgresql://postgres:postgres@localhost:5432/postgres"


# 进程内共享连接池：Agent 长期记忆存储与会话存储都复用它
@st.cache_resource
def get_pool()->ConnectionPool:
    pool = ConnectionPool(
        conninfo=DB_URI, min_size=1, max_size=5,
        kwargs={"autocommit": True, "row_factory": dict_row},
        check=ConnectionPool.check_connection, open=True,
    )
    pool.check()
    return pool
