module View.Analysis exposing (Config, heatmap, view)

import Html exposing (Html, button, div, h3, p, span, table, td, text, th, tr)
import Html.Attributes exposing (class, classList, disabled, style)
import Html.Events exposing (onClick)
import Types exposing (Analysis, Color, Move, MoveAnalysis, allColors)
import View.Tile as Tile


{-| `perspective` titles the value bar with the player it is for; `onPlay` is set
while the human may play the analysed moves.
-}
type alias Config msg =
    { perspective : String
    , hint : Maybe Move
    , thinking : Bool
    , onHint : Move -> msg
    , onPlay : Maybe (Move -> msg)
    , onAnalyse : Maybe msg
    }


topMoveCount : Int
topMoveCount =
    5


view : Config msg -> Maybe Analysis -> Html msg
view config maybeAnalysis =
    Html.aside [ class "analysis" ]
        (h3 [] [ text "Analyse" ]
            :: analyseButton config
            :: (case maybeAnalysis of
                    Just analysis ->
                        [ valueBar config analysis
                        , topMoves config analysis
                        , heatmapView analysis
                        ]

                    Nothing ->
                        [ p [ class "muted" ] [ text "Pas encore d'analyse : l'IA en publie une à chaque coup." ] ]
               )
        )


analyseButton : Config msg -> Html msg
analyseButton config =
    let
        label =
            if config.thinking then
                "L'IA réfléchit…"

            else
                "Conseil pour mon coup"
    in
    case config.onAnalyse of
        Just onAnalyse ->
            button [ class "action", onClick onAnalyse, disabled config.thinking ] [ text label ]

        Nothing ->
            button [ class "action", disabled True ] [ text label ]


percent : Float -> String
percent share =
    String.fromInt (round (share * 100)) ++ " %"


valueBar : Config msg -> Analysis -> Html msg
valueBar config analysis =
    div [ class "value" ]
        [ div [ class "value-label" ]
            [ span [] [ text config.perspective ]
            , span [ class "mono" ] [ text (percent analysis.value) ]
            ]
        , div [ class "value-track" ]
            [ div [ class "value-fill", style "width" (percent analysis.value) ] [] ]
        ]


topMoves : Config msg -> Analysis -> Html msg
topMoves config analysis =
    let
        total =
            List.sum (List.map .visits analysis.moves)
    in
    div [ class "top-moves" ]
        (div [ class "top-move header" ]
            [ span [] [ text "Coup" ]
            , span [] [ text "Visites" ]
            , span [] [ text "Prior" ]
            , span [] [ text "Q" ]
            ]
            :: List.map (topMove config total) (List.take topMoveCount analysis.moves)
        )


topMove : Config msg -> Int -> MoveAnalysis -> Html msg
topMove config total stats =
    let
        share =
            toFloat stats.visits / toFloat (max 1 total)

        play =
            case config.onPlay of
                Just onPlay ->
                    button [ class "play", onClick (onPlay stats.move) ] [ text "jouer" ]

                Nothing ->
                    text ""
    in
    div [ classList [ ( "top-move", True ), ( "hinted", config.hint == Just stats.move ) ] ]
        [ button [ class "move-label", onClick (config.onHint stats.move) ]
            [ Tile.tile [ class "mini" ] stats.move.color, text (Tile.moveLabel stats.move) ]
        , span [ class "mono" ] [ text (percent share) ]
        , span [ class "mono" ] [ text (percent stats.prior) ]
        , span [ class "mono" ] [ text (percent stats.meanValue) ]
        , play
        ]


{-| Share of the visits per source (factories, then the center) and color.
-}
heatmap : Analysis -> List ( Maybe Int, List Float )
heatmap analysis =
    let
        total =
            toFloat (max 1 (List.sum (List.map .visits analysis.moves)))

        share factory color =
            analysis.moves
                |> List.filter (\stats -> stats.move.factory == factory && stats.move.color == color)
                |> List.map .visits
                |> List.sum
                |> toFloat
                |> (\visits -> visits / total)

        sources =
            List.map Just (List.range 0 4) ++ [ Nothing ]
    in
    List.map (\factory -> ( factory, List.map (share factory) allColors )) sources


heatmapView : Analysis -> Html msg
heatmapView analysis =
    div [ class "heatmap" ]
        [ h3 [] [ text "Visites par source et couleur" ]
        , table []
            (tr [] (th [] [] :: List.map colorHeader allColors)
                :: List.map heatmapRow (heatmap analysis)
            )
        ]


colorHeader : Color -> Html msg
colorHeader color =
    th [] [ Tile.tile [ class "mini" ] color ]


heatmapRow : ( Maybe Int, List Float ) -> Html msg
heatmapRow ( factory, shares ) =
    tr []
        (th [] [ text (Tile.sourceLabel factory) ]
            :: List.map heatCell shares
        )


heatCell : Float -> Html msg
heatCell share =
    td
        [ style "background" ("rgba(31, 78, 158, " ++ String.fromFloat (min 1 (share * 1.5 + 0.05)) ++ ")")
        , classList [ ( "strong", share > 0.3 ) ]
        ]
        [ if share > 0 then
            text (percent share)

          else
            text ""
        ]
