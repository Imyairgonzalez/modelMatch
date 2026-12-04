# Recomendador de modelos de IA (Fase 3, bloque 3B)
# Corre dentro del contenedor streamlit: http://localhost:8501
#
# De donde sale cada dato:
#   Ranking        -> vistas de PostgreSQL (v_models_full y v_current_prices)
#   Historial      -> lakehouse de Iceberg, leido con Spark
#   Alternativas   -> grafo de Neo4j (candidatos) + PostgreSQL (precios)
#   Busquedas      -> tabla saved_searches de DynamoDB

import os
from datetime import datetime

import boto3
import pandas as pd
import streamlit as st
from boto3.dynamodb.conditions import Key
from neo4j import GraphDatabase
from pyspark.sql import SparkSession
from sqlalchemy import create_engine

st.set_page_config(page_title='PrecioIA', layout='wide')

# ---------------------------------------------------------------
# Configuracion
# ---------------------------------------------------------------
URI_NEO4J = 'bolt://neo4j:7687'
ENDPOINT_DYNAMODB = 'http://ministack:4566'
REGION = 'us-east-1'
TABLA_BUSQUEDAS = 'saved_searches'

RUTA_WAREHOUSE = '/home/jovyan/warehouse'
TABLA_HISTORIAL = 'local.ai_models.price_history'
TABLA_RESUMEN = 'local.ai_models.weekly_summary'

SECCIONES = ['Ranking', 'Historial', 'Alternativas', 'Búsquedas']

VENTANAS = {'Cualquiera': 0, '8K': 8000, '32K': 32000, '128K': 128000, '200K': 200000, '1M': 1000000}

# El orden se elige de una lista fija: nunca se pega texto del usuario en el ORDER BY
ORDENES = {
    'Costo mensual (menor)': 'costo, model_id',
    'Costo mensual (mayor)': 'costo DESC, model_id',
    'Ventana de contexto (mayor)': 'COALESCE(max_input_tokens, 0) DESC, model_id',
    'Modelo (A-Z)': 'model_id',
}

# Precios actuales de los modelos vigentes que tienen entrada y salida.
# El costo mensual es: entrada * millones de tokens de entrada + salida * millones de salida
BASE = '''
SELECT m.model_id, m.developer_name, m.provider_name, m.max_input_tokens,
       c.input_price_per_1m_tokens  AS entrada,
       c.output_price_per_1m_tokens AS salida,
       c.input_price_per_1m_tokens * %(tin)s + c.output_price_per_1m_tokens * %(tout)s AS costo
FROM v_models_full m
JOIN v_current_prices c ON c.model_id = m.model_id
WHERE m.in_current_catalog
  AND c.input_price_per_1m_tokens IS NOT NULL
  AND c.output_price_per_1m_tokens IS NOT NULL
  AND {condiciones}
'''


# ---------------------------------------------------------------
# Conexiones (se crean una sola vez y se reutilizan)
# ---------------------------------------------------------------
@st.cache_resource
def conectar_postgres():
    # Usuario de solo lectura (rol analista_ro)
    usuario = os.environ['APP_DB_USER']
    clave = os.environ['APP_DB_PASSWORD']
    base = os.environ['POSTGRES_DB']
    return create_engine(f'postgresql+psycopg2://{usuario}:{clave}@postgres:5432/{base}')


@st.cache_resource
def crear_sesion_spark():
    # Misma configuracion de los notebooks 03 y 04. Se crea una sola vez
    return (
        SparkSession.builder
        .master('local[*]')
        .appName('Pagina web')
        .config('spark.sql.extensions',
                'org.apache.iceberg.spark.extensions.IcebergSparkSessionExtensions')
        .config('spark.sql.catalog.local', 'org.apache.iceberg.spark.SparkCatalog')
        .config('spark.sql.catalog.local.type', 'hadoop')
        .config('spark.sql.catalog.local.warehouse', RUTA_WAREHOUSE)
        .getOrCreate()
    )


@st.cache_resource
def conectar_neo4j():
    auth = (os.environ['NEO4J_USER'], os.environ['NEO4J_PASSWORD'])
    return GraphDatabase.driver(URI_NEO4J, auth=auth)


@st.cache_resource
def conectar_dynamodb():
    # Ministack no valida las llaves: son las mismas 'test' del compose
    return boto3.resource(
        'dynamodb',
        endpoint_url=ENDPOINT_DYNAMODB,
        region_name=REGION,
        aws_access_key_id='test',
        aws_secret_access_key='test',
    )


# ---------------------------------------------------------------
# PostgreSQL
# ---------------------------------------------------------------
@st.cache_data(ttl=300)
def consultar(sql, params=None):
    # coerce_float=False: los precios no pasan por float. Ademas, todo lo que
    # se muestra sale ya redondeado y como texto desde el SQL
    return pd.read_sql(sql, conectar_postgres(), params=params, coerce_float=False)


def leer_capacidades():
    sql = 'SELECT capability_name FROM capabilities ORDER BY capability_id'
    return consultar(sql)['capability_name'].tolist()


def leer_modos():
    sql = 'SELECT DISTINCT mode FROM v_models_full WHERE in_current_catalog ORDER BY mode'
    return consultar(sql)['mode'].tolist()


def leer_desarrolladores():
    sql = 'SELECT DISTINCT developer_name FROM v_models_full WHERE in_current_catalog ORDER BY developer_name'
    return consultar(sql)['developer_name'].tolist()


def leer_ultima_semana():
    sql = 'SELECT MAX(week_start)::text AS semana FROM price_history_weekly'
    return consultar(sql).iloc[0]['semana']


def armar_condiciones(f):
    # Devuelve el texto del WHERE y sus parametros. Los valores van como parametros
    condiciones = ['m.mode = %(modo)s']
    params = {'modo': f['modo'], 'tin': f['tin'], 'tout': f['tout'], 'presupuesto': f['presupuesto']}

    if f['ventana'] > 0:
        condiciones.append('m.max_input_tokens >= %(ventana)s')
        params['ventana'] = f['ventana']
    if f['texto']:
        condiciones.append('LOWER(m.model_id) LIKE %(texto)s')
        params['texto'] = '%' + f['texto'].lower() + '%'
    if f['desarrollador'] != 'Todos':
        condiciones.append('m.developer_name = %(desarrollador)s')
        params['desarrollador'] = f['desarrollador']
    # Una condicion EXISTS por cada capacidad pedida: el modelo debe tenerlas todas
    for i, capacidad in enumerate(f['capacidades']):
        condiciones.append(f'''EXISTS (
            SELECT 1 FROM model_capabilities mc
            JOIN capabilities cp ON cp.capability_id = mc.capability_id
            WHERE mc.model_id = m.model_id AND cp.capability_name = %(cap{i})s)''')
        params[f'cap{i}'] = capacidad

    return ' AND '.join(condiciones), params


def leer_resumen(f):
    # Cuantos modelos entran comodos (costo <= mitad del presupuesto), justos y fuera
    condiciones, params = armar_condiciones(f)
    sql = f'''
    WITH candidatos AS ({BASE.format(condiciones=condiciones)})
    SELECT COUNT(*) AS total,
           COUNT(*) FILTER (WHERE 2 * costo <= %(presupuesto)s) AS comodos,
           COUNT(*) FILTER (WHERE 2 * costo > %(presupuesto)s AND costo <= %(presupuesto)s) AS justos
    FROM candidatos
    '''
    fila = consultar(sql, params).iloc[0]
    return int(fila['total']), int(fila['comodos']), int(fila['justos'])


def leer_ranking(f, orden):
    condiciones, params = armar_condiciones(f)
    sql = f'''
    WITH candidatos AS ({BASE.format(condiciones=condiciones)})
    SELECT model_id AS modelo,
           developer_name AS desarrollador,
           provider_name AS proveedor,
           max_input_tokens AS ventana,
           ROUND(entrada, 4)::text AS precio_entrada,
           ROUND(salida, 4)::text AS precio_salida,
           ROUND(costo, 2)::text AS costo_mensual,
           ROUND(100 * costo / %(presupuesto)s)::integer AS presupuesto_pct
    FROM candidatos
    WHERE costo <= %(presupuesto)s
    ORDER BY {ORDENES[orden]}
    LIMIT 100
    '''
    return consultar(sql, params)


def leer_costos(ids, modelo, tin, tout):
    # Costo mensual de los candidatos y cuanto ahorran contra el modelo elegido
    sql = '''
    WITH base AS (
        SELECT input_price_per_1m_tokens * %(tin)s + output_price_per_1m_tokens * %(tout)s AS costo
        FROM v_current_prices
        WHERE model_id = %(modelo)s
    ),
    candidatos AS (
        SELECT m.model_id, m.developer_name, m.provider_name,
               c.input_price_per_1m_tokens * %(tin)s + c.output_price_per_1m_tokens * %(tout)s AS costo
        FROM v_models_full m
        JOIN v_current_prices c ON c.model_id = m.model_id
        WHERE m.model_id IN %(ids)s
          AND c.input_price_per_1m_tokens IS NOT NULL
          AND c.output_price_per_1m_tokens IS NOT NULL
    )
    SELECT c.model_id AS modelo,
           c.developer_name AS desarrollador,
           c.provider_name AS proveedor,
           ROUND(c.costo, 2)::text AS costo_mensual,
           ROUND(100 * (b.costo - c.costo) / NULLIF(b.costo, 0), 1)::text AS ahorro_pct
    FROM candidatos c
    CROSS JOIN base b
    ORDER BY c.costo, c.model_id
    '''
    return consultar(sql, {'ids': tuple(ids), 'modelo': modelo, 'tin': tin, 'tout': tout})


# ---------------------------------------------------------------
# Lakehouse (Spark + Iceberg)
# ---------------------------------------------------------------
def texto_spark(valor):
    # Para meter un texto entre comillas simples en Spark SQL
    return valor.replace("'", "\\'")


@st.cache_data(ttl=600)
def leer_historial(model_id):
    spark = crear_sesion_spark()
    return spark.sql(f'''
        SELECT week_start, developer_name,
               input_price_per_1m_tokens  AS entrada,
               output_price_per_1m_tokens AS salida
        FROM {TABLA_HISTORIAL}
        WHERE model_id = '{texto_spark(model_id)}'
        ORDER BY week_start
    ''').toPandas()


@st.cache_data(ttl=600)
def leer_promedio_desarrollador(desarrollador):
    # Promedio semanal del precio de entrada de todos los modelos del desarrollador
    spark = crear_sesion_spark()
    return spark.sql(f'''
        SELECT week_start, avg_input_price AS promedio
        FROM {TABLA_RESUMEN}
        WHERE developer_name = '{texto_spark(desarrollador)}'
        ORDER BY week_start
    ''').toPandas()


def a_numeros(serie):
    # Solo para dibujar la grafica. No se guarda ni se calcula nada con estos valores
    return pd.to_numeric(serie)


def formato_precio(valor):
    return '—' if pd.isna(valor) else f'{valor:.4f}'


# ---------------------------------------------------------------
# Neo4j
# ---------------------------------------------------------------
@st.cache_data(ttl=600)
def buscar_alternativas(model_id, limite=30):
    # Modelos vigentes del mismo tipo que comparten capacidades con el elegido
    registros, resumen, claves = conectar_neo4j().execute_query('''
        MATCH (m:Model {model_id: $model_id})-[:HAS_CAPABILITY]->(c:Capability)
              <-[:HAS_CAPABILITY]-(alt:Model)
        WHERE alt.mode = m.mode
          AND alt.in_current_catalog = true
          AND alt.model_id <> m.model_id
        RETURN alt.model_id AS model_id, count(c) AS capacidades_comunes
        ORDER BY capacidades_comunes DESC, model_id
        LIMIT $limite
    ''', model_id=model_id, limite=limite)
    return pd.DataFrame([r.data() for r in registros])


# ---------------------------------------------------------------
# DynamoDB: busquedas guardadas
# La llave es owner (siempre 'local', no hay login) y created_at (fecha),
# asi query regresa las busquedas ordenadas por fecha
# ---------------------------------------------------------------
def obtener_tabla_busquedas():
    dynamodb = conectar_dynamodb()
    nombres = dynamodb.meta.client.list_tables()['TableNames']
    if TABLA_BUSQUEDAS in nombres:
        return dynamodb.Table(TABLA_BUSQUEDAS)
    tabla = dynamodb.create_table(
        TableName=TABLA_BUSQUEDAS,
        KeySchema=[
            {'AttributeName': 'owner', 'KeyType': 'HASH'},
            {'AttributeName': 'created_at', 'KeyType': 'RANGE'},
        ],
        AttributeDefinitions=[
            {'AttributeName': 'owner', 'AttributeType': 'S'},
            {'AttributeName': 'created_at', 'AttributeType': 'S'},
        ],
        BillingMode='PAY_PER_REQUEST',
    )
    tabla.wait_until_exists()
    return tabla


def guardar_busqueda(f, resultados, mejor):
    # Todo son textos y enteros: no hay precios en la busqueda
    item = {
        'owner': 'local',
        'created_at': datetime.now().isoformat(),
        'mode': f['modo'],
        'capabilities': list(f['capacidades']),
        'tokens_in_millions': int(f['tin']),
        'tokens_out_millions': int(f['tout']),
        'budget_usd': int(f['presupuesto']),
        'min_context': int(f['ventana']),
        'results': int(resultados),
    }
    if mejor:
        item['top_model'] = mejor
    obtener_tabla_busquedas().put_item(Item=item)


def leer_busquedas():
    tabla = obtener_tabla_busquedas()
    respuesta = tabla.query(
        KeyConditionExpression=Key('owner').eq('local'),
        ScanIndexForward=False,   # las mas recientes primero
        Limit=20,
    )
    filas = []
    for item in respuesta['Items']:
        filas.append({
            'fecha': item['created_at'][:19].replace('T', ' '),
            'tipo': item['mode'],
            'capacidades': ', '.join(item['capabilities']) or '—',
            'entrada (M tokens)': int(item['tokens_in_millions']),
            'salida (M tokens)': int(item['tokens_out_millions']),
            'presupuesto (USD)': int(item['budget_usd']),
            'ventana mínima': int(item['min_context']),
            'resultados': int(item['results']),
            'mejor modelo': item.get('top_model', '—'),
        })
    return pd.DataFrame(filas)


# ---------------------------------------------------------------
# Pantalla: encabezado, caso de uso y resumen
# ---------------------------------------------------------------
def cargar_estilos():
    ruta = os.path.join(os.path.dirname(__file__), 'estilos.css')
    with open(ruta) as archivo:
        st.markdown(f'<style>{archivo.read()}</style>', unsafe_allow_html=True)


def mostrar_encabezado():
    semana = leer_ultima_semana()
    st.markdown(
        f'<div class="barra"><span class="marca">▍precio_ia</span>'
        f'<span class="dato">datos al {semana}</span></div>'
        '<div class="titulo">El modelo de IA más barato para tu caso</div>'
        '<div class="subtitulo">Elige capacidades y presupuesto. El ranking sale de los '
        'precios actuales del catálogo.</div>',
        unsafe_allow_html=True,
    )


def pedir_caso():
    # Capacidades como chips y cinco campos en una fila
    _, centro, _ = st.columns([1, 8, 1])
    with centro:
        capacidades = st.pills(
            'Capacidades', leer_capacidades(), selection_mode='multi',
            format_func=lambda nombre: nombre.replace('_', ' '),
            label_visibility='collapsed',
        )
    st.write('')

    modos = leer_modos()
    columnas = st.columns(5)
    modo = columnas[0].selectbox('Tipo', modos, index=modos.index('chat'))
    ventana = columnas[1].selectbox('Ventana mínima', list(VENTANAS))
    tin = columnas[2].number_input('Entrada · M tokens/mes', min_value=0, value=10, step=1)
    tout = columnas[3].number_input('Salida · M tokens/mes', min_value=0, value=2, step=1)
    presupuesto = columnas[4].number_input('Presupuesto · USD/mes', min_value=1, value=100, step=10)

    return {
        'modo': modo,
        'capacidades': capacidades or [],
        'ventana': VENTANAS[ventana],
        'tin': int(tin),
        'tout': int(tout),
        'presupuesto': int(presupuesto),
        'texto': '',
        'desarrollador': 'Todos',
    }


def segmento(cantidad, total, clase):
    return f'<div class="seg {clase}" style="width:{100 * cantidad / total}%"></div>'


def mostrar_resumen(f):
    total, comodos, justos = leer_resumen(f)
    if total == 0:
        st.markdown('<div class="resumen">Ningún modelo vigente tiene esas capacidades.</div>',
                    unsafe_allow_html=True)
        return
    fuera = total - comodos - justos
    barra = segmento(comodos, total, 'verde') + segmento(justos, total, 'ambar') + segmento(fuera, total, 'rojo')
    st.markdown(
        f'<div class="resumen"><b>{comodos}</b> de <b>{total}</b> modelos entran cómodos '
        f'· {justos} justos · {fuera} fuera del presupuesto</div>'
        f'<div class="semaforo">{barra}</div>'
        f'<div class="conteo"><span class="verde">cómodos {comodos}</span> &nbsp; '
        f'<span class="ambar">justos {justos}</span> &nbsp; <span class="rojo">fuera {fuera}</span></div>'
        '<div class="nota">Cómodo: el costo mensual es la mitad del presupuesto o menos. '
        'Justo: está entre la mitad y el presupuesto. Fuera: lo supera.</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------
# Secciones
# ---------------------------------------------------------------
def mostrar_ranking(f):
    c1, c2, c3 = st.columns([4, 2, 2])
    f['texto'] = c1.text_input('Buscar', placeholder='Buscar modelos...', label_visibility='collapsed').strip()
    f['desarrollador'] = c2.selectbox('Desarrollador', ['Todos'] + leer_desarrolladores())
    orden = c3.selectbox('Ordenar por', list(ORDENES))

    ranking = leer_ranking(f, orden)
    if ranking.empty:
        st.info('Ningún modelo cumple estos filtros. Prueba con más presupuesto o menos capacidades.')
        return

    st.caption('Haz clic en una fila para ver su historial y sus alternativas.')
    evento = st.dataframe(
        ranking,
        hide_index=True,
        on_select='rerun',
        selection_mode='single-row',
        column_config={
            'modelo': st.column_config.TextColumn('Modelo'),
            'desarrollador': st.column_config.TextColumn('Desarrollador'),
            'proveedor': st.column_config.TextColumn('Proveedor'),
            'ventana': st.column_config.NumberColumn('Ventana', format='%d'),
            'precio_entrada': st.column_config.TextColumn('Entrada / 1M'),
            'precio_salida': st.column_config.TextColumn('Salida / 1M'),
            'costo_mensual': st.column_config.TextColumn('USD / mes'),
            'presupuesto_pct': st.column_config.ProgressColumn(
                'Del presupuesto', min_value=0, max_value=100, format='%d%%'),
        },
    )

    filas = evento.selection.rows
    if filas:
        st.session_state['modelo'] = ranking.iloc[filas[0]]['modelo']
    if st.session_state.get('modelo'):
        st.caption(f'Modelo elegido: {st.session_state["modelo"]}')

    if st.button('Guardar esta búsqueda'):
        guardar_busqueda(f, len(ranking), ranking.iloc[0]['modelo'])
        st.toast('Búsqueda guardada en DynamoDB')


def mostrar_historial():
    modelo = st.session_state.get('modelo')
    if not modelo:
        st.info('Elige un modelo en el Ranking (clic en su fila).')
        return

    with st.spinner('Leyendo el lakehouse (la primera vez se inicia Spark)...'):
        historial = leer_historial(modelo)
    if historial.empty:
        st.info(f'{modelo} no tiene historial: es uno de los modelos del catálogo sin semanas registradas.')
        return

    desarrollador = historial.iloc[0]['developer_name']
    promedio = leer_promedio_desarrollador(desarrollador)

    st.subheader(modelo)
    ultimo = historial.iloc[-1]
    c1, c2, c3 = st.columns(3)
    c1.metric('Entrada · USD / 1M (última semana)', formato_precio(ultimo['entrada']))
    c2.metric('Salida · USD / 1M (última semana)', formato_precio(ultimo['salida']))
    c3.metric('Semanas con datos', len(historial))

    nombre_promedio = f'promedio de entrada de {desarrollador}'
    grafica = historial[['week_start', 'entrada', 'salida']].merge(promedio, on='week_start', how='left')
    grafica.columns = ['semana', 'entrada del modelo', 'salida del modelo', nombre_promedio]
    grafica['semana'] = pd.to_datetime(grafica['semana'])
    for columna in grafica.columns[1:]:
        grafica[columna] = a_numeros(grafica[columna])

    st.line_chart(grafica.set_index('semana'), color=['#22c55e', '#f59e0b', '#8a8a8a'])
    st.caption('El promedio del desarrollador incluye todos sus modelos con precio de entrada esa semana.')


def mostrar_alternativas(f):
    modelo = st.session_state.get('modelo')
    if not modelo:
        st.info('Elige un modelo en el Ranking (clic en su fila).')
        return

    st.subheader(f'Alternativas a {modelo}')
    candidatos = buscar_alternativas(modelo)
    if candidatos.empty:
        st.info('El grafo no encontró modelos con capacidades en común.')
        return

    costos = leer_costos(candidatos['model_id'].tolist(), modelo, f['tin'], f['tout'])
    tabla = costos.merge(candidatos, left_on='modelo', right_on='model_id', how='left')
    tabla = tabla[['modelo', 'desarrollador', 'proveedor', 'capacidades_comunes', 'costo_mensual', 'ahorro_pct']]

    st.caption('Neo4j propone los modelos del mismo tipo con capacidades en común; '
               'PostgreSQL les pone el precio con tu caso de uso. Un ahorro positivo es más barato que el elegido.')
    st.dataframe(
        tabla,
        hide_index=True,
        column_config={
            'modelo': st.column_config.TextColumn('Modelo'),
            'desarrollador': st.column_config.TextColumn('Desarrollador'),
            'proveedor': st.column_config.TextColumn('Proveedor'),
            'capacidades_comunes': st.column_config.NumberColumn('Capacidades en común', format='%d'),
            'costo_mensual': st.column_config.TextColumn('USD / mes'),
            'ahorro_pct': st.column_config.TextColumn('Ahorro (%)'),
        },
    )


def mostrar_busquedas():
    st.subheader('Búsquedas guardadas')
    busquedas = leer_busquedas()
    if busquedas.empty:
        st.info('Todavía no hay búsquedas. Guarda una desde el Ranking.')
        return
    st.dataframe(busquedas, hide_index=True)


# ---------------------------------------------------------------
# Programa principal
# ---------------------------------------------------------------
def main():
    cargar_estilos()
    mostrar_encabezado()
    f = pedir_caso()
    mostrar_resumen(f)

    # Solo se dibuja la seccion elegida: asi Spark y Neo4j no se tocan hasta que hacen falta
    seccion = st.segmented_control('Sección', SECCIONES, default=SECCIONES[0],
                                   label_visibility='collapsed') or SECCIONES[0]
    st.write('')
    if seccion == 'Ranking':
        mostrar_ranking(f)
    elif seccion == 'Historial':
        mostrar_historial()
    elif seccion == 'Alternativas':
        mostrar_alternativas(f)
    else:
        mostrar_busquedas()


main()
