module Encoders exposing (color, move, simulations)

import Json.Encode as Encode exposing (Value)
import Types exposing (Color(..), Move)


color : Color -> Value
color tile =
    Encode.string <|
        case tile of
            Blue ->
                "blue"

            Yellow ->
                "yellow"

            Red ->
                "red"

            Black ->
                "black"

            White ->
                "white"


nullableInt : Maybe Int -> Value
nullableInt =
    Maybe.map Encode.int >> Maybe.withDefault Encode.null


move : Move -> Value
move chosen =
    Encode.object
        [ ( "factory", nullableInt chosen.factory )
        , ( "color", color chosen.color )
        , ( "line", nullableInt chosen.line )
        ]


simulations : Int -> Value
simulations count =
    Encode.object [ ( "simulations", Encode.int count ) ]
